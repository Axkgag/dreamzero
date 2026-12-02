"""Serve MobileManiBench WAM with real-history cache rebuilding.

The client may send either one 30 Hz observation or a batch of observations on
each call.  Only timestamped real RGB/state samples are retained.  Every plan
request resets the model cache, prefills up to three complete 1.6 s real blocks,
and returns a 48-tick plan whose first 16 ticks are marked executable.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

EVAL_SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts/eval"
if str(EVAL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPT_DIR))

import numpy as np
import torch
import tyro
from openpi_client.base_policy import BasePolicy

from eval_utils.policy_server import PolicyServerConfig, WebsocketPolicyServer
from groot.vla.data.transform.mobile_plan import MobilePlanTransform
from groot.vla.utils.mobilemanibench_receding_horizon import (
    RealObservationBuffer,
    TimedMobileObservation,
    executable_waypoint_indices,
    reset_wam_cache,
)
from scripts.eval.evaluate_mobilemanibench_multiblock_plan import (
    _physical_predictions,
    _resolve_plan_spec,
    _resolve_stats_path,
    build_transform_and_collator,
    prepare_inference_batch,
)
from scripts.eval.evaluate_mobilemanibench_plan import (
    initialize_distributed,
    load_model,
    sample_seed,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_FLOW_SAMPLING_SEED = 1140


def _first(obs: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in obs:
            return obs[key]
    raise KeyError(f"Observation is missing all supported keys: {keys}")


def _as_time_batch(value: Any, count: int, width: int | None = None) -> np.ndarray:
    result = np.asarray(value)
    if result.ndim == (1 if width is not None else 3):
        result = result[None]
    if len(result) == 1 and count > 1:
        result = np.repeat(result, count, axis=0)
    if len(result) != count:
        raise ValueError(f"Expected {count} observations, got shape {result.shape}")
    return result


def derive_flow_sampling_seed(
    base_seed: int,
    *,
    episode_id: int,
    request_id: int,
    block_index: int,
    block_anchor_tick: int,
) -> int:
    """按 episode、在线请求和 cache replay block 派生确定性 Flow seed。"""
    return sample_seed(
        int(base_seed),
        [
            (int(episode_id), int(request_id)),
            (int(block_index), int(block_anchor_tick)),
        ],
    )


class MobileManiBenchWAMRuntime(BasePolicy):
    def __init__(
        self,
        *,
        model: Any,
        cfg: Any,
        model_transform: Any,
        collator: Any,
        plan_transform: MobilePlanTransform,
        model_init_seed: int = 42,
        flow_sampling_seed: int = DEFAULT_FLOW_SAMPLING_SEED,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.model_transform = model_transform
        self.collator = collator
        self.plan_transform = plan_transform
        # model_init_seed 只用于记录模型构建时复现冻结参数的随机初始化；
        # Flow 推理不得复用它，而是从独立基准 seed 为每个请求/block 派生。
        self.model_init_seed = int(model_init_seed)
        self.flow_sampling_seed = int(flow_sampling_seed)
        self.local_offsets = [int(value) for value in cfg.plan_local_offsets]
        self.anchors = [int(value) for value in cfg.block_anchor_offsets]
        self.blocks = len(self.anchors)
        self.waypoints = len(self.local_offsets)
        self.flow_tokens_per_block = 2 * self.waypoints
        inference = cfg.inference
        self.prediction_horizon_ticks = int(inference.prediction_horizon_ticks)
        self.execution_horizon_ticks = int(inference.execution_horizon_ticks)
        if not bool(inference.rebuild_cache_from_real_history):
            raise ValueError("This runtime requires rebuild_cache_from_real_history=true")
        self.buffer = RealObservationBuffer(
            video_fps=float(cfg.video_fps),
            block_duration_seconds=self.prediction_horizon_ticks
            / float(cfg.control_fps),
            max_history_blocks=self.blocks - 1,
        )
        self.prompt = ""
        self.episode_id: int | None = None
        self.request_count = 0
        self.last_request_id: int | None = None
        self.last_anchor_tick: int | None = None
        self.last_anchor_sim_time: float | None = None

    def _append_observations(self, obs: dict[str, Any]) -> None:
        head = np.asarray(
            _first(obs, "video.head", "observation/exterior_image_0_left")
        )
        wrist = np.asarray(
            _first(obs, "video.wrist", "observation/wrist_image_left")
        )
        if head.ndim == 3:
            head = head[None]
        if wrist.ndim == 3:
            wrist = wrist[None]
        count = len(head)
        if len(wrist) != count:
            raise ValueError("Head and wrist history lengths differ")
        timestamps = np.asarray(
            obs.get("timestamps", obs.get("timestamp", time.monotonic())),
            dtype=np.float64,
        ).reshape(-1)
        if len(timestamps) == 1 and count > 1:
            raise ValueError("Batched RGB requires one timestamp per observation")
        eef_position = _as_time_batch(
            _first(obs, "state.eef_position", "observation/eef_position"),
            count,
            3,
        )
        eef_rotation = _as_time_batch(
            _first(obs, "state.eef_rotation_rpy", "observation/eef_rotation_rpy"),
            count,
            3,
        )
        latest = self.buffer.latest_timestamp
        latest = -np.inf if latest is None else latest
        for index, timestamp in enumerate(timestamps):
            if float(timestamp) <= latest:
                continue
            self.buffer.append(
                TimedMobileObservation(
                    timestamp=float(timestamp),
                    head_rgb=np.asarray(head[index]),
                    wrist_rgb=np.asarray(wrist[index]),
                    eef_position=np.asarray(eef_position[index], dtype=np.float32),
                    eef_rotation_rpy=np.asarray(
                        eef_rotation[index], dtype=np.float32
                    ),
                )
            )
            latest = float(timestamp)

    def _raw_sample(
        self, observations: list[TimedMobileObservation]
    ) -> dict[str, Any]:
        current = observations[-1]
        physical_state = np.concatenate(
            [current.eef_position, current.eef_rotation_rpy]
        ).astype(np.float32)
        video_count = len(observations)
        latent_count = 1 + max(0, video_count - 1) // 4
        # 在线推理没有未来 GT plan，因此三种 plan supervision mask 均为 false。
        # 训练 transform 仍要求这些字段存在，以保持 train/eval 输入 schema 一致。
        plan_valid = np.zeros((self.blocks, self.waypoints), np.bool_)
        plan_real_valid = np.zeros_like(plan_valid)
        plan_hold_valid = np.zeros_like(plan_valid)

        # observations 全部来自仿真中的真实已到达帧，不包含终点 hold padding。
        video_valid = np.ones(video_count, np.bool_)
        video_real_valid = np.ones_like(video_valid)
        video_hold_valid = np.zeros_like(video_valid)
        video_latent_valid = np.ones(latent_count, np.bool_)
        video_latent_real_valid = np.ones_like(video_latent_valid)
        video_latent_hold_valid = np.zeros_like(video_latent_valid)
        block_valid = np.ones(self.blocks, np.bool_)
        return {
            "video.head": np.stack([item.head_rgb for item in observations]),
            "video.wrist": np.stack([item.wrist_rgb for item in observations]),
            "annotation.task": [self.prompt],
            "base_plan": np.zeros((self.blocks, self.waypoints, 4), np.float32),
            "manipulator_plan": np.zeros(
                (self.blocks, self.waypoints, int(self.cfg.max_manipulator_action_dim)),
                np.float32,
            ),
            "plan_valid": plan_valid,
            "plan_real_valid": plan_real_valid,
            "plan_hold_valid": plan_hold_valid,
            "base_dim_mask": np.ones((self.blocks, self.waypoints, 4), np.bool_),
            "manipulator_dim_mask": np.ones(
                (self.blocks, self.waypoints, int(self.cfg.max_manipulator_action_dim)),
                np.bool_,
            ),
            "plan_local_offsets": np.asarray(self.local_offsets, np.int64),
            "plan_time_seconds": np.asarray(self.local_offsets, np.float32)
            / float(self.cfg.control_fps),
            "block_anchor_offsets": np.asarray(self.anchors, np.int64),
            "global_plan_offsets": np.asarray(
                [anchor + offset for anchor in self.anchors for offset in self.local_offsets],
                np.int64,
            ),
            "block_state_valid": np.ones(self.blocks, np.bool_),
            "block_valid": block_valid,
            "num_valid_blocks": np.int64(block_valid.sum()),
            "num_real_blocks": np.int64(block_valid.sum()),
            "video_valid": video_valid,
            "video_real_valid": video_real_valid,
            "video_hold_valid": video_hold_valid,
            "video_latent_valid": video_latent_valid,
            "video_latent_real_valid": video_latent_real_valid,
            "video_latent_hold_valid": video_latent_hold_valid,
            "physical_block_state": np.repeat(
                physical_state[None], self.blocks, axis=0
            ),
            "eef_rotation_representation": str(
                self.cfg.eef_rotation_representation
            ),
            "sample_phase_id": np.int64(-1),
            "sample_task_id": np.int64(-1),
            "sampled_block_slot": np.int64(-1),
            "sampled_horizon": np.int64(-1),
            "full_window": np.bool_(True),
            "terminal_block_slot": np.int64(-1),
            "terminal_local_offset": np.int64(-1),
            "hold_ticks": np.int64(0),
            "success_hold": np.bool_(False),
        }

    def _validate_request(self, obs: dict[str, Any]) -> int:
        contract = str(obs.get("contract", ""))
        if contract != "wam_g1_plan_v2_receding":
            raise ValueError(f"Expected wam_g1_plan_v2_receding, got {contract!r}")
        if self.episode_id is None:
            raise RuntimeError("Call reset({'episode_id': ...}) before the first infer")
        episode_id = int(obs.get("episode_id", -1))
        if episode_id != self.episode_id:
            raise ValueError(
                f"Request episode_id={episode_id} does not match reset episode "
                f"{self.episode_id}"
            )
        request_id = int(obs.get("request_id", -1))
        if request_id < 0 or (
            self.last_request_id is not None and request_id <= self.last_request_id
        ):
            raise ValueError("request_id must be non-negative and strictly increasing")
        anchor_tick = int(obs.get("anchor_tick", -1))
        anchor_sim_time = float(obs.get("anchor_sim_time", np.nan))
        if anchor_tick < 0 or not np.isfinite(anchor_sim_time):
            raise ValueError("anchor_tick/anchor_sim_time are invalid")
        timestamps = np.asarray(obs.get("timestamps"), dtype=np.float64).reshape(-1)
        if timestamps.size < 1 or not np.isfinite(timestamps).all():
            raise ValueError("timestamps must contain finite simulation times")
        if timestamps.size > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("timestamps must be strictly increasing")
        if not np.isclose(timestamps[-1], anchor_sim_time, atol=1e-8, rtol=0.0):
            raise ValueError("The final timestamp must equal anchor_sim_time")
        expected_count = 1 if self.request_count == 0 else self.execution_horizon_ticks
        if timestamps.size != expected_count:
            raise ValueError(
                f"Request {self.request_count} expected {expected_count} newly observed "
                f"30 Hz frames, got {timestamps.size}"
            )
        head = np.asarray(obs.get("video.head"))
        wrist = np.asarray(obs.get("video.wrist"))
        expected_rgb_shape = (expected_count, 520, 520, 3)
        if head.shape != expected_rgb_shape or wrist.shape != expected_rgb_shape:
            raise ValueError(
                "Raw camera batches must match the training capture geometry: "
                f"expected={expected_rgb_shape}, head={head.shape}, wrist={wrist.shape}"
            )
        if head.dtype != np.uint8 or wrist.dtype != np.uint8:
            raise ValueError("Raw camera batches must be uint8 RGB")
        eef_position = np.asarray(obs.get("state.eef_position"))
        eef_rotation = np.asarray(obs.get("state.eef_rotation_rpy"))
        if eef_position.shape != (expected_count, 3) or eef_rotation.shape != (
            expected_count,
            3,
        ):
            raise ValueError("EEF state history must align one-to-one with RGB history")
        if not np.isfinite(eef_position).all() or not np.isfinite(eef_rotation).all():
            raise ValueError("EEF state history contains NaN/Inf")
        if float(obs.get("camera_fps", np.nan)) != float(self.cfg.control_fps):
            raise ValueError("camera_fps must equal the 30 Hz control observation rate")
        if str(obs.get("camera_grid", "")) != "head_top_left,wrist_top_right,black_bottom":
            raise ValueError("camera_grid does not match the training transform")
        if self.last_anchor_tick is not None:
            expected_tick = self.last_anchor_tick + self.execution_horizon_ticks
            expected_time = self.last_anchor_sim_time + (
                self.execution_horizon_ticks / float(self.cfg.control_fps)
            )
            if anchor_tick != expected_tick:
                raise ValueError(
                    f"Anchor tick must advance by {self.execution_horizon_ticks}: "
                    f"expected {expected_tick}, got {anchor_tick}"
                )
            if not np.isclose(anchor_sim_time, expected_time, atol=1e-6, rtol=0.0):
                raise ValueError(
                    "Anchor simulation time is not synchronized with control ticks: "
                    f"expected {expected_time:.9f}, got {anchor_sim_time:.9f}"
                )
            expected_timestamps = self.last_anchor_sim_time + (
                np.arange(1, self.execution_horizon_ticks + 1, dtype=np.float64)
                / float(self.cfg.control_fps)
            )
            if not np.allclose(timestamps, expected_timestamps, atol=1e-6, rtol=0.0):
                raise ValueError(
                    "Observation timestamps must be the 16 consecutive control ticks "
                    "after the previous anchor"
                )
        prompt = str(obs.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        if self.prompt and prompt != self.prompt:
            raise ValueError("prompt cannot change within one episode")
        self.prompt = prompt
        return request_id

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        request_id = self._validate_request(obs)
        started = time.perf_counter()
        self._append_observations(obs)
        sequence = self.buffer.rebuild_sequence()
        action_head = self.model.action_head
        reset_wam_cache(action_head)
        output = None
        history_blocks = len(sequence) - 1
        root_anchor_tick = int(obs["anchor_tick"]) - (
            history_blocks * self.prediction_horizon_ticks
        )
        flow_sampling_blocks: list[dict[str, int]] = []
        for block_index, observations in enumerate(sequence):
            block_anchor_tick = (
                root_anchor_tick + block_index * self.prediction_horizon_ticks
            )
            inference_seed = derive_flow_sampling_seed(
                self.flow_sampling_seed,
                episode_id=int(self.episode_id),
                request_id=request_id,
                block_index=block_index,
                block_anchor_tick=block_anchor_tick,
            )
            action_head.seed = inference_seed
            flow_sampling_blocks.append(
                {
                    "block_index": block_index,
                    "block_anchor_tick": block_anchor_tick,
                    "seed": inference_seed,
                }
            )
            batch = prepare_inference_batch(
                self._raw_sample(observations),
                self.model_transform,
                self.collator,
                self.flow_tokens_per_block,
            )
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                output = self.model.get_action(batch)
        assert output is not None
        base, manipulator, base_prior, eef_prior = _physical_predictions(
            output,
            self.plan_transform,
            int(action_head.manipulator_action_dim),
        )
        if not np.isfinite(base).all() or not np.isfinite(manipulator).all():
            raise ValueError("Decoded physical plan contains NaN/Inf")
        if base.shape != (self.waypoints, 4):
            raise ValueError(f"Unexpected decoded Base plan shape: {base.shape}")
        if manipulator.shape != (
            self.waypoints,
            int(action_head.manipulator_action_dim),
        ):
            raise ValueError(
                f"Unexpected decoded manipulator plan shape: {manipulator.shape}"
            )
        anchor_tick = int(obs["anchor_tick"])
        anchor_sim_time = float(obs["anchor_sim_time"])
        input_count = int(np.asarray(obs["timestamps"]).size)
        inference_latency_s = time.perf_counter() - started
        executable = np.asarray(
            executable_waypoint_indices(
                self.local_offsets, self.execution_horizon_ticks
            ),
            np.int64,
        )
        result: dict[str, Any] = {
            "contract": "wam_g1_plan_v2_receding",
            "request_id": request_id,
            "episode_id": int(self.episode_id),
            "anchor_tick": anchor_tick,
            "anchor_sim_time": anchor_sim_time,
            "output_space": "physical",
            # *_pred/target_tick_offsets 是 Isaac 共用客户端的标准字段；无后缀字段
            # 保留给 v2 离线工具。两组字段引用相同物理计划，不做二次解码。
            "base_plan_pred": base.astype(np.float32),
            "manipulator_plan_pred": manipulator.astype(np.float32),
            "target_tick_offsets": np.asarray(self.local_offsets, np.int64),
            "base_plan": base.astype(np.float32),
            "manipulator_plan": manipulator.astype(np.float32),
            "plan_local_offsets": np.asarray(self.local_offsets, np.int64),
            "block_anchor_offsets": np.asarray(self.anchors, np.int64),
            "executable_waypoint_indices": executable,
            "prediction_horizon_ticks": self.prediction_horizon_ticks,
            "execution_horizon_ticks": self.execution_horizon_ticks,
            "real_history_blocks": len(sequence) - 1,
            "inference_latency_s": inference_latency_s,
            "io_diagnostics": {
                "protocol": "wam_g1_plan_v2_receding",
                "request_sequence_index": self.request_count,
                "input_observation_count": input_count,
                "input_first_sim_time": float(np.asarray(obs["timestamps"])[0]),
                "input_last_sim_time": float(np.asarray(obs["timestamps"])[-1]),
                "buffer_latest_sim_time": float(self.buffer.latest_timestamp),
                "cache_rebuilt_from_real_history": True,
                "predicted_rgb_persisted": False,
                "real_history_blocks": len(sequence) - 1,
                "prediction_horizon_ticks": self.prediction_horizon_ticks,
                "execution_horizon_ticks": self.execution_horizon_ticks,
                "model_init_seed": self.model_init_seed,
                "flow_sampling_seed_base": self.flow_sampling_seed,
                "flow_sampling_blocks": flow_sampling_blocks,
                "output_contract_pass": True,
            },
        }
        if base_prior is not None:
            result["base_prior"] = np.asarray(base_prior, np.float32)
        if eef_prior is not None:
            result["eef_prior"] = np.asarray(eef_prior, np.float32)
        self.last_request_id = request_id
        self.last_anchor_tick = anchor_tick
        self.last_anchor_sim_time = anchor_sim_time
        self.request_count += 1
        return result

    def reset(self, reset_info: dict[str, Any]) -> None:
        episode_id = int(reset_info.get("episode_id", -1))
        if episode_id < 0:
            raise ValueError("reset requires a non-negative episode_id")
        self.buffer.clear()
        self.prompt = ""
        self.episode_id = episode_id
        self.request_count = 0
        self.last_request_id = None
        self.last_anchor_tick = None
        self.last_anchor_sim_time = None
        reset_wam_cache(self.model.action_head)


def main(
    checkpoint: str,
    dataset_root: str = "/mnt/yihao/datasets/MobileManiBench/MobileManipVLA_dreamzero_g1_5tasks/g1",
    port: int = 8000,
    host: str = "0.0.0.0",
    num_inference_steps: int = 16,
) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    checkpoint_path = Path(checkpoint).resolve()
    root = Path(dataset_root).resolve()
    # checkpoint 的 conf.yaml 保存了训练机上的绝对数据集路径。显式把当前
    # --dataset-root 传给加载器，使模型内部的 plan stats 等依赖也使用部署路径。
    os.environ["DREAMZERO_MOBILEMANIBENCH_ROOT"] = str(root)
    device, mesh, rank, world_size = initialize_distributed()
    if world_size != 1 or rank != 0:
        raise ValueError("The websocket runtime currently supports one GPU")
    model, cfg = load_model(
        checkpoint_path, device, mesh, int(num_inference_steps)
    )
    expected_contract = {
        "control_fps": 30.0,
        "video_fps": 5.0,
        "video_sample_stride": 6,
        "plan_local_offsets": [1, 2, 4, 8, 16, 32, 48],
        "block_anchor_offsets": [0, 48, 96, 144],
        "prediction_horizon_ticks": 48,
        "execution_horizon_ticks": 16,
    }
    actual_contract = {
        "control_fps": float(cfg.control_fps),
        "video_fps": float(cfg.video_fps),
        "video_sample_stride": int(cfg.video_sample_stride),
        "plan_local_offsets": [int(value) for value in cfg.plan_local_offsets],
        "block_anchor_offsets": [int(value) for value in cfg.block_anchor_offsets],
        "prediction_horizon_ticks": int(cfg.inference.prediction_horizon_ticks),
        "execution_horizon_ticks": int(cfg.inference.execution_horizon_ticks),
    }
    if actual_contract != expected_contract:
        raise ValueError(
            "Checkpoint does not implement the synchronized v2 timing contract: "
            f"expected={expected_contract}, actual={actual_contract}"
        )
    if str(cfg.eef_rotation_representation) != "anchor_base_rotation6d":
        raise ValueError(
            "The Isaac v2 controller currently requires "
            "eef_rotation_representation=anchor_base_rotation6d"
        )
    anchors, offsets, _ = _resolve_plan_spec(cfg)
    stats_path = _resolve_stats_path(root, cfg, anchors, offsets)
    model_transform, collator = build_transform_and_collator(cfg, stats_path)
    plan_transform = MobilePlanTransform(
        stats_path=stats_path,
        eef_rotation_representation=str(cfg.eef_rotation_representation),
    )
    runtime = MobileManiBenchWAMRuntime(
        model=model,
        cfg=cfg,
        model_transform=model_transform,
        collator=collator,
        plan_transform=plan_transform,
        # 训练 seed 只负责 checkpoint 缺失冻结权重时的确定性模型初始化。
        model_init_seed=int(cfg.get("seed", 42)),
        # Flow 使用与官方离线评估相同的独立基准 seed；每次实际采样还会
        # 结合 episode/request/cache replay block 再派生，避免逐 plan 复用 42。
        flow_sampling_seed=int(
            cfg.inference.get("flow_sampling_seed", DEFAULT_FLOW_SAMPLING_SEED)
        ),
    )
    server = WebsocketPolicyServer(
        policy=runtime,
        server_config=PolicyServerConfig(
            image_resolution=(160, 320),
            needs_wrist_camera=True,
            n_external_cameras=1,
            needs_session_id=True,
            action_space="cartesian_position",
        ),
        host=host,
        port=port,
    )
    LOGGER.info(
        "Serving real-history MobileManiBench WAM on %s:%d with "
        "model_init_seed=%d, flow_sampling_seed_base=%d",
        host,
        port,
        runtime.model_init_seed,
        runtime.flow_sampling_seed,
    )
    server.serve_forever()


if __name__ == "__main__":
    tyro.cli(main)
