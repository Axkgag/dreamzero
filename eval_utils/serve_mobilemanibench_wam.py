#!/usr/bin/env python3
"""通过 websocket 提供 MobileManiBench WAM Base/EEF 物理计划。

服务契约是 ``wam_g1_plan_v1``。它与 DROID 的 8D joint-action server 不同，
返回 ``base_plan_pred``、``manipulator_plan_pred`` 和 checkpoint 对应的 offsets。
live inference 只使用请求中已经到达的 RGB/state；构造的 action 仅用于提供模型
shape/mask，不含 GT 未来动作。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "scripts" / "eval"
for path in (REPO_ROOT, EVAL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def matrix_to_rpy(matrix: np.ndarray) -> np.ndarray:
    """XYZ fixed-axis RPY，与 MobileManiBench state.eef_rotation_rpy 对齐。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"anchor/eef_rotation 必须是有限 [3,3]，实际为 {matrix.shape}")
    pitch = float(np.arctan2(-matrix[2, 0], np.hypot(matrix[0, 0], matrix[1, 0])))
    if abs(abs(pitch) - np.pi / 2.0) < 1e-7:
        roll = 0.0
        yaw = float(np.arctan2(-matrix[0, 1], matrix[1, 1]))
    else:
        roll = float(np.arctan2(matrix[2, 1], matrix[2, 2]))
        yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


class MobileManiBenchWamPolicy:
    """将 websocket request 转为 checkpoint 的单 active-block 推理 batch。"""

    def __init__(
        self,
        checkpoint: Path,
        plan_stats: Path,
        state_stats: Path,
        num_inference_steps: int,
        seed: int,
    ) -> None:
        import torch
        from omegaconf import OmegaConf

        from evaluate_mobilemanibench_multiblock_plan import (
            _physical_predictions,
            _resolve_plan_spec,
            build_transform_and_collator,
            prepare_inference_batch,
        )
        from evaluate_mobilemanibench_plan import (
            initialize_distributed,
            load_model,
            reset_sampler_state,
        )
        from groot.vla.data.transform import MobilePlanTransform

        self.torch = torch
        self._physical_predictions = _physical_predictions
        self._prepare_inference_batch = prepare_inference_batch
        self._reset_sampler_state = reset_sampler_state
        self.seed = int(seed)

        device, mesh, rank, world_size = initialize_distributed()
        if world_size != 1 or rank != 0:
            raise ValueError(
                "当前 websocket server 只支持单进程；双 GPU checkpoint 请先增加 rank-0 RPC 广播"
            )
        self.device = device
        self.model, cfg = load_model(
            checkpoint.resolve(), device, mesh, int(num_inference_steps)
        )
        self.cfg = cfg
        self.block_anchors, self.local_offsets, _ = _resolve_plan_spec(cfg)
        self.flow_tokens_per_block = 2 * len(self.local_offsets)
        if int(self.model.action_head.action_horizon) != self.flow_tokens_per_block:
            raise ValueError(
                "checkpoint action_horizon 与 2 * plan_waypoints_per_block 不一致"
            )

        # checkpoint config 中的旧绝对路径可能不适用于部署机，显式覆盖两类 stats。
        transform_cfg = OmegaConf.create(
            OmegaConf.to_container(cfg.train_dataset.plan_transform, resolve=False)
        )
        transforms = transform_cfg.get("transforms")
        if transforms is None or len(transforms) < 2:
            raise ValueError("checkpoint 缺少 MobileBlockPlan + model transform")
        transforms[0]["stats_path"] = str(plan_stats.resolve())
        transforms[1]["state_stats_path"] = str(state_stats.resolve())
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        cfg.train_dataset.plan_transform = transform_cfg
        self.model_transform, self.collator = build_transform_and_collator(
            cfg, plan_stats.resolve()
        )
        self.plan_transform = MobilePlanTransform(stats_path=plan_stats.resolve())
        self.manipulator_dim = int(self.model.action_head.manipulator_action_dim)
        self.num_blocks = len(self.block_anchors)
        self.waypoints = len(self.local_offsets)
        self.current_episode_id: int | None = None

    @staticmethod
    def _uint8_clip(value: Any, name: str) -> np.ndarray:
        clip = np.asarray(value)
        if clip.ndim != 4 or clip.shape[-1] != 3 or clip.dtype != np.uint8:
            raise ValueError(f"{name} 必须是 [T,H,W,3] uint8 RGB，实际为 {clip.shape}/{clip.dtype}")
        if clip.shape[0] < 1:
            raise ValueError(f"{name} 不能为空")
        return clip

    def _live_sample(self, request: dict[str, Any]) -> dict[str, Any]:
        head = self._uint8_clip(request["observation/head_rgb"], "head_rgb")
        wrist = self._uint8_clip(request["observation/wrist_rgb"], "wrist_rgb")
        if head.shape[0] != wrist.shape[0]:
            raise ValueError("Head/Wrist live clip 帧数不一致")
        eef_position = np.asarray(request["anchor/eef_position"], dtype=np.float32)
        eef_rpy = matrix_to_rpy(request["anchor/eef_rotation"])

        # Collator 在裁剪到当前 state block 前需要完整 multiblock shape；这里只重复
        # 当前 state，prepare_inference_batch() 随后严格保留第一个 block。
        state_position = np.repeat(eef_position[None, :], self.num_blocks, axis=0)
        state_rpy = np.repeat(eef_rpy[None, :], self.num_blocks, axis=0)
        base = np.zeros((self.num_blocks, self.waypoints, 4), dtype=np.float32)
        base[..., 3] = 1.0
        manipulator = np.zeros(
            (self.num_blocks, self.waypoints, self.manipulator_dim), dtype=np.float32
        )
        manipulator[..., 3] = 1.0
        manipulator[..., 7] = 1.0
        manipulator_dim_mask = np.zeros_like(manipulator, dtype=bool)
        # G1 使用 EEF 9D + hand 1D；其余 11 维是跨机器人 padding。
        manipulator_dim_mask[..., : min(10, self.manipulator_dim)] = True
        global_offsets = (
            np.asarray(self.block_anchors)[:, None] + np.asarray(self.local_offsets)[None, :]
        ).reshape(-1)
        return {
            "video.head": head,
            "video.wrist": wrist,
            "state.eef_position": state_position,
            "state.eef_rotation_rpy": state_rpy,
            "annotation.task": str(request["prompt"]),
            "base_plan": base,
            "manipulator_plan": manipulator,
            "plan_valid": np.ones((self.num_blocks, self.waypoints), dtype=bool),
            "base_dim_mask": np.ones_like(base, dtype=bool),
            "manipulator_dim_mask": manipulator_dim_mask,
            "plan_local_offsets": np.asarray(self.local_offsets, dtype=np.int64),
            "plan_time_seconds": np.asarray(self.local_offsets, dtype=np.float32)
            / float(request.get("camera_fps", 30.0)),
            "block_anchor_offsets": np.asarray(self.block_anchors, dtype=np.int64),
            "global_plan_offsets": global_offsets.astype(np.int64),
            "block_state_valid": np.asarray(
                [True] + [False] * (self.num_blocks - 1), dtype=bool
            ),
        }

    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("contract") != "wam_g1_plan_v1":
            raise ValueError("不支持的请求 contract")
        required = (
            "request_id",
            "episode_id",
            "anchor_tick",
            "anchor_sim_time",
            "observation/head_rgb",
            "observation/wrist_rgb",
            "anchor/eef_position",
            "anchor/eef_rotation",
            "prompt",
        )
        missing = [key for key in required if key not in request]
        if missing:
            raise KeyError(f"WAM 请求缺少字段: {missing}")
        episode_id = int(request["episode_id"])
        if episode_id != self.current_episode_id:
            self.reset({"episode_id": episode_id})
        inference_seed = self.seed + int(request["request_id"])
        self._reset_sampler_state(self.model.action_head, inference_seed)
        batch = self._prepare_inference_batch(
            self._live_sample(request),
            self.model_transform,
            self.collator,
            self.flow_tokens_per_block,
        )
        if int(batch["state"].shape[1]) != 1:
            raise ValueError("live inference 必须只暴露当前 state block")
        started = time.perf_counter()
        with self.torch.inference_mode(), self.torch.autocast(
            device_type="cuda", dtype=self.torch.bfloat16
        ):
            output = self.model.get_action(batch)
        latency = time.perf_counter() - started
        base, manipulator, _, _ = self._physical_predictions(
            output, self.plan_transform, self.manipulator_dim
        )
        return {
            "contract": "wam_g1_plan_v1",
            "request_id": int(request["request_id"]),
            "episode_id": episode_id,
            "anchor_tick": int(request["anchor_tick"]),
            "anchor_sim_time": float(request["anchor_sim_time"]),
            "base_plan_pred": base,
            "manipulator_plan_pred": manipulator,
            "target_tick_offsets": np.asarray(self.local_offsets, dtype=np.int64),
            "block_anchor_offsets": np.asarray(self.block_anchors, dtype=np.int64),
            "output_space": "physical",
            "inference_latency_s": latency,
        }

    def reset(self, reset_info: dict[str, Any]) -> None:
        self.current_episode_id = int(reset_info.get("episode_id", -1))
        self._reset_sampler_state(self.model.action_head, self.seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--plan-stats", type=Path, required=True)
    parser.add_argument("--state-stats", type=Path, required=True)
    parser.add_argument("--num-inference-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1140)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    from eval_utils.policy_server import PolicyServerConfig, WebsocketPolicyServer

    args = parse_args()
    policy = MobileManiBenchWamPolicy(
        checkpoint=args.checkpoint,
        plan_stats=args.plan_stats,
        state_stats=args.state_stats,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
    )
    server_config = PolicyServerConfig(
        image_resolution=None,
        needs_wrist_camera=True,
        n_external_cameras=1,
        needs_session_id=True,
        action_space="mobile_base_eef_plan",
    )
    WebsocketPolicyServer(
        policy=policy,
        server_config=server_config,
        host=args.host,
        port=args.port,
    ).serve_forever()


if __name__ == "__main__":
    main()
