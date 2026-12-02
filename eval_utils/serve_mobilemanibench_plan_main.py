#!/usr/bin/env python3
"""在 DreamZero main 分支上提供 MobileManiBench Base/EEF 计划服务。

服务只接收当前时刻已经观测到的 Head/Wrist RGB 和 EEF 状态，不读取未来帧。
模型输出在服务端逆归一化为物理量，并通过 ``wam_g1_plan_v1`` 返回给 Isaac 进程。

推荐双卡启动：
  python -m torch.distributed.run --standalone --nproc_per_node=2 \
    eval_utils/serve_mobilemanibench_plan_main.py ...
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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

from eval_utils.wam_g1_validation.geometry import pose_world_to_base
from eval_utils.wam_g1_validation.dynamics import evaluate_plan_dynamics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--path-prefix-from",
        default="/mnt/yihao",
        help="checkpoint 配置中训练机的旧路径前缀。",
    )
    parser.add_argument(
        "--path-prefix-to",
        default="/data/yihao",
        help="4090 上对应的新路径前缀。",
    )
    # checkpoint-10000 的离线验证使用 16 steps；在线服务必须保持同一采样契约。
    parser.add_argument("--num-inference-steps", type=int, default=16)
    parser.add_argument(
        "--seed",
        type=int,
        default=1140,
        help="Flow 推理噪声的基础种子；与模型初始化种子相互独立。",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--low-vram",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="为 24GB GPU 启用 T5 逐层 CPU offload，并按需搬运 CLIP/VAE。",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="只检查配置、stats 和基础权重路径，不加载模型。",
    )
    return parser.parse_args()


def matrix_to_rpy(matrix: np.ndarray) -> np.ndarray:
    """将 world rotation matrix 转为训练状态使用的 XYZ fixed-axis RPY。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"anchor/eef_rotation 必须为有限 [3,3]，实际为 {matrix.shape}")
    pitch = float(np.arctan2(-matrix[2, 0], np.hypot(matrix[0, 0], matrix[1, 0])))
    if abs(abs(pitch) - np.pi / 2.0) < 1e-7:
        roll = 0.0
        yaw = float(np.arctan2(-matrix[0, 1], matrix[1, 1]))
    else:
        roll = float(np.arctan2(matrix[2, 1], matrix[2, 2]))
        yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


def rewrite_prefix(value: Any, old: str, new: str) -> Any:
    """递归替换训练机绝对路径；不修改 checkpoint 中保存的原始配置文件。"""
    if isinstance(value, str):
        return new + value[len(old) :] if old and value.startswith(old) else value
    if isinstance(value, dict):
        return {key: rewrite_prefix(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite_prefix(item, old, new) for item in value]
    return value


def resolved_config(args: argparse.Namespace):
    from omegaconf import OmegaConf

    config_path = args.checkpoint.resolve() / "experiment_cfg" / "conf.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    rewritten = rewrite_prefix(raw, args.path_prefix_from, args.path_prefix_to)
    cfg = OmegaConf.create(rewritten)

    plan_stats = args.dataset_root.resolve() / "meta" / "plan_stats.json"
    state_stats = args.dataset_root.resolve() / "meta" / "stats.json"
    transforms = cfg.train_dataset.plan_transform.transforms
    for transform in transforms:
        target = str(transform.get("_target_", ""))
        if target.endswith("MobilePlanTransform"):
            transform.stats_path = str(plan_stats)
        if target.endswith("MobilePlanCotrainTransform"):
            transform.state_stats_path = str(state_stats)
    return cfg, plan_stats, state_stats


def model_init_seed_from_config(cfg: Any) -> int:
    """读取训练时模型实例化使用的 seed，并拒绝配置内相互矛盾的值。"""
    training_seed = int(cfg.training_args.seed)
    root_seed = cfg.get("seed")
    if root_seed is not None and int(root_seed) != training_seed:
        raise ValueError(
            "checkpoint conf.yaml 中 seed 与 training_args.seed 不一致: "
            f"{int(root_seed)} != {training_seed}"
        )
    return training_seed


def required_runtime_paths(cfg: Any, checkpoint: Path, plan_stats: Path, state_stats: Path) -> dict[str, Path]:
    inner = cfg.model.config.action_head_cfg.config
    dit_dir = Path(inner.diffusion_model_cfg.diffusion_model_pretrained_path)
    tokenizer_dir = Path(cfg.data_collator.tokenizer_path)
    return {
        "checkpoint_overlay": checkpoint / "model.safetensors",
        "plan_stats": plan_stats,
        "state_stats": state_stats,
        "wan_dit_index": dit_dir / "diffusion_pytorch_model.safetensors.index.json",
        "wan_dit_shard_1": dit_dir / "diffusion_pytorch_model-00001-of-00003.safetensors",
        "wan_dit_shard_2": dit_dir / "diffusion_pytorch_model-00002-of-00003.safetensors",
        "wan_dit_shard_3": dit_dir / "diffusion_pytorch_model-00003-of-00003.safetensors",
        "wan_t5": Path(inner.text_encoder_cfg.text_encoder_pretrained_path),
        "wan_clip": Path(inner.image_encoder_cfg.image_encoder_pretrained_path),
        "wan_vae": Path(inner.vae_cfg.vae_pretrained_path),
        "tokenizer_json": tokenizer_dir / "tokenizer.json",
        "tokenizer_config": tokenizer_dir / "tokenizer_config.json",
        "tokenizer_sentencepiece": tokenizer_dir / "spiece.model",
    }


def path_check_report(args: argparse.Namespace, cfg: Any, plan_stats: Path, state_stats: Path) -> dict[str, Any]:
    paths = required_runtime_paths(cfg, args.checkpoint.resolve(), plan_stats, state_stats)
    entries = {}
    for name, path in paths.items():
        exists = path.is_file()
        entries[name] = {"path": str(path), "exists": exists}
    inner = cfg.model.config.action_head_cfg.config
    offsets = [int(value) for value in inner.plan_time_offsets]
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "path_prefix": {"from": args.path_prefix_from, "to": args.path_prefix_to},
        "plan_offsets": offsets,
        "control_fps": float(inner.control_fps),
        "action_horizon": int(inner.action_horizon),
        "plan_horizon": int(inner.plan_horizon),
        "manipulator_dim": int(inner.manipulator_action_dim),
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        "model_init_seed": model_init_seed_from_config(cfg),
        "sampler_base_seed": int(args.seed),
        "paths": entries,
    }
    report["ready"] = all(item["exists"] for item in entries.values())
    return report


def _enable_low_vram_inference(model: Any, device: Any) -> None:
    """保留 DiT/控制头在本 rank GPU，冻结编码器使用 CPU offload。"""
    import torch

    action_head = model.action_head
    # 父模块 .to() 会递归搬运所有子模块。先临时摘下 T5，避免其约 11GB
    # 参数与 DiT 同时常驻；随后用仓库内置 wrapper 在前向时逐层流式计算。
    text_encoder = action_head.text_encoder
    action_head.text_encoder = torch.nn.Identity()
    model.to(device=device, dtype=torch.bfloat16)
    action_head.text_encoder = text_encoder
    action_head._device = device
    action_head.enable_vram_management()
    # 完整 post_initialize() 只额外创建这一推理状态字段；低显存路径禁用 TRT。
    action_head.trt_engine = None

    # 完整 post_initialize() 会再次把所有冻结编码器搬到 GPU。低显存模式只需
    # 初始化 DiT RoPE；不启用 torch.compile，避免额外缓存占用。
    if hasattr(action_head.model, "post_initialize"):
        action_head.model.post_initialize()
    elif hasattr(action_head.model, "rope") and hasattr(
        action_head.model.rope, "post_initialize"
    ):
        action_head.model.rope.post_initialize()

    original_encode_image = action_head.encode_image

    def encode_image_with_temporary_modules(*args: Any, **kwargs: Any):
        action_head.image_encoder.to(device=device, dtype=torch.bfloat16)
        action_head.vae.to(device=device, dtype=torch.bfloat16)
        action_head.image_encoder.eval()
        action_head.vae.eval()
        action_head._vae_device_ready = True
        # 数据 transform/collator 的视频默认留在 CPU；冻结 CLIP/VAE 被临时
        # 搬到当前 rank 后，输入图像也必须与其位于同一设备。
        call_args = list(args)
        if call_args and isinstance(call_args[0], torch.Tensor):
            call_args[0] = call_args[0].to(device=device, non_blocking=True)
        try:
            return original_encode_image(*call_args, **kwargs)
        finally:
            # 编码结果仍留在本 rank GPU；只释放冻结权重。
            action_head.image_encoder.to(device="cpu")
            action_head.vae.to(device="cpu")
            action_head._vae_device_ready = False
            torch.cuda.empty_cache()

    action_head.encode_image = encode_image_with_temporary_modules
    # 服务空闲时也不让 CLIP/VAE 常驻显存。
    action_head.image_encoder.to(device="cpu")
    action_head.vae.to(device="cpu")
    torch.cuda.empty_cache()


def load_model_from_config(
    checkpoint: Path,
    cfg: Any,
    device: Any,
    mesh: Any,
    steps: int,
    low_vram: bool,
    model_init_seed: int,
):
    """沿用 main evaluator 的加载规则，但使用已重写路径的内存配置。"""
    import torch
    from hydra.utils import instantiate
    from transformers import set_seed

    from evaluate_mobilemanibench_plan import (
        load_weights_into_model,
        resolve_optional_checkpoint,
    )

    # 训练入口同样在 instantiate(cfg.model) 之前调用 transformers.set_seed。
    # checkpoint 使用 save_lora_only 时，不在 overlay 中的新增冻结参数必须依赖
    # 相同 seed 重建，否则即使 LoRA 权重完全一致，推理模型也会发生变化。
    set_seed(int(model_init_seed))
    print(
        f"[seed] model initialization seed={int(model_init_seed)}",
        flush=True,
    )
    model = instantiate(cfg.model)
    base_checkpoint = resolve_optional_checkpoint(cfg.get("pretrained_model_path"))
    if base_checkpoint is not None:
        load_weights_into_model(
            model, base_checkpoint, "pretrained base", allow_unexpected=True
        )
    action_head = model.action_head
    if (
        hasattr(action_head, "inject_lora_after_loading")
        and action_head.config.defer_lora_injection
    ):
        action_head.inject_lora_after_loading()
    load_weights_into_model(model, checkpoint, "trained overlay")
    gc.collect()
    model.eval()
    model.requires_grad_(False)
    if action_head.train_architecture == "lora":
        action_head.model = action_head.model.merge_and_unload()
    action_head.num_inference_steps = int(steps)
    if not 1 <= action_head.num_inference_steps <= len(action_head.dit_step_mask):
        raise ValueError(
            f"--num-inference-steps 必须位于 [1,{len(action_head.dit_step_mask)}]"
        )
    if low_vram:
        _enable_low_vram_inference(model, device)
    else:
        model.to(device=device, dtype=torch.bfloat16)
        model.post_initialize()
    if mesh is not None:
        model.parallelize(device_mesh=mesh)
    return model


class MainBranchMobilePlanPolicy:
    """main checkpoint 的单时刻、单计划窗口在线推理适配器。"""

    def __init__(self, args: argparse.Namespace, cfg: Any) -> None:
        import torch
        from hydra.utils import instantiate

        from evaluate_mobilemanibench_plan import initialize_distributed, reset_sampler_state
        from groot.vla.data.transform import MobilePlanTransform

        self.torch = torch
        self.model_init_seed = model_init_seed_from_config(cfg)
        self.seed = int(args.seed)
        self.num_inference_steps = int(args.num_inference_steps)
        dataset_root = args.dataset_root.resolve()
        with (dataset_root / "meta" / "info.json").open("r", encoding="utf-8") as handle:
            dataset_info = json.load(handle)
        with (dataset_root / "meta" / "stats.json").open("r", encoding="utf-8") as handle:
            self.state_statistics = json.load(handle)["observation.state"]
        with (dataset_root / "meta" / "plan_stats.json").open(
            "r", encoding="utf-8"
        ) as handle:
            self.plan_statistics = json.load(handle)["statistics"]
        head_shape = dataset_info["features"]["observation.images.head"]["shape"]
        wrist_shape = dataset_info["features"]["observation.images.wrist"]["shape"]
        if head_shape != wrist_shape or len(head_shape) != 3 or int(head_shape[2]) != 3:
            raise ValueError(
                f"训练数据 Head/Wrist 相机契约不一致: {head_shape} / {wrist_shape}"
            )
        self.raw_camera_shape = tuple(int(value) for value in head_shape)
        self.control_fps = float(dataset_info["fps"])
        self.device, self.mesh, self.rank, self.world_size = initialize_distributed()
        self.model = load_model_from_config(
            args.checkpoint.resolve(),
            cfg,
            self.device,
            self.mesh,
            args.num_inference_steps,
            args.low_vram,
            self.model_init_seed,
        )
        self.reset_sampler_state = reset_sampler_state
        self.model_transform = instantiate(cfg.train_dataset.plan_transform)
        self.model_transform.eval()
        self.collator = instantiate(cfg.data_collator)
        self.plan_transform = MobilePlanTransform(
            stats_path=args.dataset_root.resolve() / "meta" / "plan_stats.json"
        )
        inner = cfg.model.config.action_head_cfg.config
        self.offsets = np.asarray(inner.plan_time_offsets, dtype=np.int64)
        self.manipulator_dim = int(inner.manipulator_action_dim)
        self.current_episode_id: int | None = None

    @staticmethod
    def _rgb_clip(value: Any, name: str) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
            raise ValueError(f"{name} 应为 [T,H,W,3] uint8 RGB，实际为 {array.shape}/{array.dtype}")
        if array.shape[0] < 1 or not np.isfinite(array).all():
            raise ValueError(f"{name} 为空或包含非有限值")
        # main 模型只接收当前帧，杜绝把未来/历史 GT 误当推理条件。
        return np.ascontiguousarray(array[-1:])

    def _state_condition(self, request: dict[str, Any]) -> np.ndarray:
        """验证客户端 state，并强制使用训练定义的当前 Base 局部 EEF pose。"""
        supplied = np.asarray(request["observation/state"], dtype=np.float32)
        if supplied.shape != (6,) or not np.isfinite(supplied).all():
            raise ValueError(f"observation/state 必须是有限 [6]，实际为 {supplied.shape}")
        position_base, rotation_base = pose_world_to_base(
            np.asarray(request["anchor/base_pose"], dtype=np.float64),
            np.asarray(request["anchor/eef_position"], dtype=np.float64),
            np.asarray(request["anchor/eef_rotation"], dtype=np.float64),
            float(request["anchor/base_height"]),
        )
        derived = np.concatenate([position_base, matrix_to_rpy(rotation_base)]).astype(
            np.float32
        )
        if not np.allclose(supplied, derived, atol=1e-4, rtol=0.0):
            raise ValueError(
                "observation/state 与 anchor pose 推导的 Base-relative EEF state 不一致: "
                f"supplied={supplied.tolist()} derived={derived.tolist()}"
            )
        return supplied

    def _batch_to_device(self, value: Any) -> Any:
        """递归搬运 collator 输出，等价于 evaluator 的 device-aware DataLoader。"""
        if isinstance(value, self.torch.Tensor):
            return value.to(device=self.device, non_blocking=True)
        if isinstance(value, dict):
            return {key: self._batch_to_device(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._batch_to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._batch_to_device(item) for item in value)
        return value

    def _sample(self, request: dict[str, Any]) -> dict[str, Any]:
        head = self._rgb_clip(request["observation/head_rgb"], "head_rgb")
        wrist = self._rgb_clip(request["observation/wrist_rgb"], "wrist_rgb")
        expected_clip_shape = (1, *self.raw_camera_shape)
        if head.shape != expected_clip_shape or wrist.shape != expected_clip_shape:
            raise ValueError(
                "在线原始相机必须与训练数据采集分辨率一致，实际为 "
                f"{head.shape}/{wrist.shape}，期望为 {expected_clip_shape}"
            )
        state = self._state_condition(request)
        eef_position = state[:3]
        eef_rpy = state[3:6]
        horizon = len(self.offsets)
        base = np.zeros((horizon, 4), dtype=np.float32)
        base[:, 3] = 1.0
        manipulator = np.zeros((horizon, self.manipulator_dim), dtype=np.float32)
        # rotation6D 的单位旋转为前两行 [1,0,0, 0,1,0]。
        manipulator[:, 3] = 1.0
        manipulator[:, 7] = 1.0
        manipulator_mask = np.zeros_like(manipulator, dtype=bool)
        manipulator_mask[:, : min(10, self.manipulator_dim)] = True
        return {
            "video.head": head,
            "video.wrist": wrist,
            "state.eef_position": eef_position[None],
            "state.eef_rotation_rpy": eef_rpy[None],
            "annotation.task": str(request["prompt"]),
            "base_plan": base,
            "manipulator_plan": manipulator,
            "plan_valid": np.ones(horizon, dtype=bool),
            "base_dim_mask": np.ones_like(base, dtype=bool),
            "manipulator_dim_mask": manipulator_mask,
            "plan_time_offsets": self.offsets.copy(),
            "plan_time_seconds": self.offsets.astype(np.float32)
            / float(request.get("camera_fps", 30.0)),
        }

    def _validate_request(self, request: dict[str, Any]) -> None:
        if request.get("contract") != "wam_g1_plan_v1":
            raise ValueError("不支持的请求 contract")
        required = (
            "request_id",
            "episode_id",
            "anchor_tick",
            "anchor_sim_time",
            "observation/head_rgb",
            "observation/wrist_rgb",
            "observation/state",
            "anchor/base_pose",
            "anchor/base_height",
            "anchor/eef_position",
            "anchor/eef_rotation",
            "prompt",
        )
        missing = [key for key in required if key not in request]
        if missing:
            raise KeyError(f"WAM 请求缺少字段: {missing}")
        if str(request.get("camera_grid", "")) != "head_top_left,wrist_top_right,black_bottom":
            raise ValueError("camera_grid 与训练网格契约不一致")
        if not np.isclose(float(request.get("camera_fps", -1.0)), self.control_fps):
            raise ValueError(
                f"camera_fps/control_fps 必须与训练数据的 {self.control_fps} Hz 一致"
            )

    def infer_local(self, request: dict[str, Any]) -> dict[str, Any] | None:
        self._validate_request(request)
        episode_id = int(request["episode_id"])
        if episode_id != self.current_episode_id:
            self.reset_local({"episode_id": episode_id})
        sampler_seed = self.seed + int(request["request_id"])
        self.reset_sampler_state(self.model.action_head, sampler_seed)
        sample = self._sample(request)
        # _sample 已校验客户端状态与 anchor 推导值一致；这里保留同一物理状态，
        # 供逆归一化后的计划执行逐 horizon 动态检查。
        state_condition = np.asarray(request["observation/state"], dtype=np.float32)
        transformed = self.model_transform(sample)
        normalized_state = np.asarray(transformed["state"], dtype=np.float32)
        batch = self._batch_to_device(self.collator([transformed]))
        started = time.perf_counter()
        with self.torch.inference_mode(), self.torch.autocast(
            device_type="cuda", dtype=self.torch.bfloat16
        ):
            output = self.model.get_action(batch)
        latency = time.perf_counter() - started
        if self.rank != 0:
            return None
        physical = self.plan_transform.unapply(
            {
                "base_action": output["base_plan_pred"].detach().float().cpu(),
                "manipulator_action": output["manipulator_plan_pred"].detach().float().cpu(),
            }
        )
        physical_base = np.asarray(physical["base_plan"])
        physical_manipulator = np.asarray(physical["manipulator_plan"])
        yaw_vector_norm = np.linalg.norm(physical_base[..., 2:4], axis=-1)
        rotation_rows = physical_manipulator[..., 3:9].reshape(
            *physical_manipulator.shape[:-1], 2, 3
        )
        rotation_row_norm = np.linalg.norm(rotation_rows, axis=-1)
        rotation_abs_cos = np.abs(
            np.sum(rotation_rows[..., 0, :] * rotation_rows[..., 1, :], axis=-1)
            / np.maximum(rotation_row_norm[..., 0] * rotation_row_norm[..., 1], 1e-12)
        )
        base_xy_min = np.asarray(self.plan_statistics["base_xy"]["min"])
        base_xy_max = np.asarray(self.plan_statistics["base_xy"]["max"])
        eef_xyz_min = np.asarray(self.plan_statistics["eef_xyz"]["min"])
        eef_xyz_max = np.asarray(self.plan_statistics["eef_xyz"]["max"])
        base_xy_in_training_range = (physical_base[..., :2] >= base_xy_min) & (
            physical_base[..., :2] <= base_xy_max
        )
        eef_xyz_in_training_range = (physical_manipulator[..., :3] >= eef_xyz_min) & (
            physical_manipulator[..., :3] <= eef_xyz_max
        )
        training_dynamics = evaluate_plan_dynamics(
            self.offsets,
            physical_base,
            physical_manipulator,
            state_condition,
        )
        global_minmax_pass = bool(
            np.all(base_xy_in_training_range) and np.all(eef_xyz_in_training_range)
        )
        output_contract_pass = bool(
            global_minmax_pass and training_dynamics["temporal_contract_pass"]
        )
        return {
            "contract": "wam_g1_plan_v1",
            "request_id": int(request["request_id"]),
            "episode_id": episode_id,
            "anchor_tick": int(request["anchor_tick"]),
            "anchor_sim_time": float(request["anchor_sim_time"]),
            "base_plan_pred": physical_base,
            "manipulator_plan_pred": physical_manipulator,
            "target_tick_offsets": self.offsets.copy(),
            "block_anchor_offsets": np.asarray([0], dtype=np.int64),
            "output_space": "physical",
            "inference_latency_s": latency,
            "checkpoint_branch": "main",
            "io_diagnostics": {
                "raw_head_shape": list(sample["video.head"].shape),
                "raw_wrist_shape": list(sample["video.wrist"].shape),
                "state_semantics": "eef_pose_in_current_base_xyz_rpy",
                "state_physical": np.asarray(request["observation/state"]),
                "state_normalized": normalized_state,
                "state_normalization_saturated": np.abs(normalized_state) >= 1.0 - 1e-6,
                "num_inference_steps": self.num_inference_steps,
                "model_init_seed": self.model_init_seed,
                "sampler_seed": sampler_seed,
                "base_yaw_vector_norm": yaw_vector_norm,
                "eef_rotation6d_row_norm": rotation_row_norm,
                "eef_rotation6d_abs_cos": rotation_abs_cos,
                "base_xy_in_training_minmax": base_xy_in_training_range,
                "eef_xyz_in_training_minmax": eef_xyz_in_training_range,
                "global_minmax_pass": global_minmax_pass,
                "training_dynamics": training_dynamics,
                "output_contract_pass": output_contract_pass,
            },
        }

    def reset_local(self, reset_info: dict[str, Any]) -> None:
        self.current_episode_id = int(reset_info.get("episode_id", -1))
        self.reset_sampler_state(self.model.action_head, self.seed)


class RankZeroPolicy:
    """WebSocket 只在 rank 0 监听；每次请求广播给其余模型并行 rank。"""

    def __init__(self, policy: MainBranchMobilePlanPolicy):
        self.policy = policy

    def _broadcast(self, operation: str, payload: dict[str, Any]) -> None:
        if self.policy.world_size > 1:
            values = [{"operation": operation, "payload": payload}]
            self.policy.torch.distributed.broadcast_object_list(values, src=0)

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        self._broadcast("infer", observation)
        result = self.policy.infer_local(observation)
        assert result is not None
        return result

    def reset(self, reset_info: dict[str, Any]) -> None:
        # 客户端通常不再单独调用该端点；保留兼容行为时仅重置 rank 0。
        # 下一次 infer 会把 episode_id 广播给所有 rank，并在 infer_local 内让
        # 每个 rank 同步重置，因此无需为 reset 额外发起一次 NCCL collective。
        self.policy.reset_local(reset_info)


def worker_loop(policy: MainBranchMobilePlanPolicy) -> None:
    """非零 rank 等待 rank 0 的请求，并同步参与模型前向。"""
    while True:
        values: list[Any] = [None]
        policy.torch.distributed.broadcast_object_list(values, src=0)
        message = values[0]
        operation = message["operation"]
        if operation == "infer":
            policy.infer_local(message["payload"])
        elif operation == "reset":
            policy.reset_local(message["payload"])
        elif operation == "shutdown":
            return
        else:
            raise ValueError(f"未知分布式操作: {operation}")


def main() -> int:
    args = parse_args()
    cfg, plan_stats, state_stats = resolved_config(args)
    report = path_check_report(args, cfg, plan_stats, state_stats)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if args.check_only:
        return 0 if report["ready"] else 2
    if not report["ready"]:
        missing = [name for name, value in report["paths"].items() if not value["exists"]]
        raise FileNotFoundError(f"WAM 运行文件未就绪: {missing}")

    from eval_utils.policy_server import PolicyServerConfig, WebsocketPolicyServer

    policy = MainBranchMobilePlanPolicy(args, cfg)
    print(
        f"[WAM main] MODEL_LOADED rank={policy.rank + 1}/{policy.world_size} "
        f"device={policy.device}",
        flush=True,
    )
    # 模型加载耗时在两张卡上可能不一致。显式同步后再让 rank 1 进入 worker
    # broadcast，避免首次 NCCL communicator 建立时触发冷启动超时。
    if policy.world_size > 1:
        policy.torch.distributed.barrier(device_ids=[policy.rank])
    if policy.rank != 0:
        try:
            worker_loop(policy)
        finally:
            policy.torch.distributed.destroy_process_group()
        return 0
    rank_zero_policy = RankZeroPolicy(policy)
    server = WebsocketPolicyServer(
        policy=rank_zero_policy,
        server_config=PolicyServerConfig(
            image_resolution=None,
            needs_wrist_camera=True,
            n_external_cameras=1,
            needs_session_id=True,
            action_space="mobile_base_eef_plan",
        ),
        host=args.host,
        port=args.port,
        ready_message=(
            f"[WAM main] READY ws://{args.host}:{args.port} "
            f"world_size={policy.world_size}; 可以启动 Isaac 客户端"
        ),
    )
    try:
        server.serve_forever()
    finally:
        if policy.world_size > 1:
            rank_zero_policy._broadcast("shutdown", {})
            policy.torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
