#!/usr/bin/env python3
"""在 multiblock-wam 分支上提供带 KV cache 的 MobileManiBench 计划服务。

服务只接收当前时刻已经观测到的 Head/Wrist RGB 和 EEF 状态，不读取未来帧。
模型输出在服务端逆归一化为物理量，并通过 ``wam_g1_plan_v1`` 返回给 Isaac 进程。

在线使用连续滚动 cache：episode 的第一个请求输入当前 1 帧并建立 cache，后续
请求均输入从上一锚点到当前锚点已经到达的 9 帧。底层局部注意力持续淘汰旧 KV，
不会在训练样本的四-block 边界清空历史。每次仍输出 local offsets 2/4/8。

推荐双卡启动：
  python -m torch.distributed.run --standalone --nproc_per_node=2 \
    eval_utils/serve_mobilemanibench_multiblock_wam.py ...
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "scripts" / "eval"
for path in (REPO_ROOT, EVAL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval_utils.wam_g1_validation.geometry import pose_world_to_base
from eval_utils.wam_g1_validation.dynamics import (
    DEFAULT_STATS_PATH,
    evaluate_plan_dynamics,
)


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
    # 离线 evaluator 默认使用 16 steps；在线服务必须保持同一采样契约。
    parser.add_argument("--num-inference-steps", type=int, default=16)
    parser.add_argument(
        "--seed",
        type=int,
        default=1140,
        help="Flow 推理噪声的基础种子；模型初始化 seed 自动读取 checkpoint 配置。",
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


def override_runtime_stats_paths(
    value: Any, plan_stats: Path, state_stats: Path
) -> Any:
    """递归覆盖模型、loss 和 transform 内重复保存的训练机 stats 路径。"""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in {"plan_stats_path", "mobilemanibench_plan_stats_path"}:
                result[key] = str(plan_stats)
            elif key == "state_stats_path":
                result[key] = str(state_stats)
            elif (
                key == "stats_path"
                and isinstance(item, str)
                and "dynamic_plan_stats" in item
            ):
                result[key] = str(plan_stats)
            else:
                result[key] = override_runtime_stats_paths(
                    item, plan_stats, state_stats
                )
        return result
    if isinstance(value, list):
        return [
            override_runtime_stats_paths(item, plan_stats, state_stats)
            for item in value
        ]
    return value


def evaluate_training_dynamics_optional(
    target_tick_offsets: Any,
    base_plan: Any,
    manipulator_plan: Any,
    state_condition: Any,
) -> dict[str, Any]:
    """返回训练动态诊断；旧统计未覆盖 multiblock offset 时明确标记不可用。"""
    try:
        report = evaluate_plan_dynamics(
            target_tick_offsets,
            base_plan,
            manipulator_plan,
            state_condition,
        )
        report["available"] = True
        return report
    except ValueError as error:
        # 当前随代码发布的动态统计来自旧单帧计划，只覆盖
        # [1,4,8,12,16,24]；multiblock 的本地 offset 包含 2。该诊断不是
        # 模型输出解码的一部分，在 unrestricted 模式下不能阻止计划返回。
        if "动态统计缺少 plan offsets" not in str(error):
            raise
        return {
            "source": str(DEFAULT_STATS_PATH.resolve()),
            "available": False,
            "reason": str(error),
            "target_tick_offsets": np.asarray(target_tick_offsets, dtype=np.int64),
            "temporal_contract_pass": None,
        }


def resolved_config(args: argparse.Namespace):
    from omegaconf import OmegaConf
    from evaluate_mobilemanibench_multiblock_plan import (
        _resolve_plan_spec,
        _resolve_stats_path,
    )

    config_path = args.checkpoint.resolve() / "experiment_cfg" / "conf.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False)
    rewritten = rewrite_prefix(raw, args.path_prefix_from, args.path_prefix_to)
    cfg = OmegaConf.create(rewritten)

    anchors, local_offsets, _ = _resolve_plan_spec(cfg)
    # 统计文件的哈希规范随标签表示升级过。checkpoint 若记录了具体 basename，
    # 必须优先在部署数据集内按该名字重定位，不能用当前代码重新算出的新哈希替代。
    configured_stats = cfg.get("mobilemanibench_plan_stats_path")
    if configured_stats is not None:
        configured_path = Path(str(configured_stats)).expanduser()
        relocated = (
            args.dataset_root.resolve()
            / "meta"
            / "dynamic_plan_stats"
            / configured_path.name
        )
        if relocated.is_file():
            cfg.mobilemanibench_plan_stats_path = str(relocated)
    plan_stats = _resolve_stats_path(
        args.dataset_root.resolve(), cfg, anchors, local_offsets
    )
    state_stats = args.dataset_root.resolve() / "meta" / "stats.json"
    deployed = override_runtime_stats_paths(
        OmegaConf.to_container(cfg, resolve=False), plan_stats, state_stats
    )
    cfg = OmegaConf.create(deployed)
    transforms = cfg.train_dataset.plan_transform.transforms
    for transform in transforms:
        target = str(transform.get("_target_", ""))
        if target.endswith("MobileBlockPlanTransform"):
            transform.stats_path = str(plan_stats)
        if target.endswith(
            ("MobilePlanCotrainTransform", "MobileBlockPlanCotrainTransform")
        ):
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
        "action_head_plan_stats": Path(inner.plan_stats_path),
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
    from evaluate_mobilemanibench_multiblock_plan import _resolve_plan_spec

    paths = required_runtime_paths(cfg, args.checkpoint.resolve(), plan_stats, state_stats)
    entries = {}
    for name, path in paths.items():
        exists = path.is_file()
        entries[name] = {"path": str(path), "exists": exists}
    inner = cfg.model.config.action_head_cfg.config
    anchors, offsets, block_stride = _resolve_plan_spec(cfg)
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "path_prefix": {"from": args.path_prefix_from, "to": args.path_prefix_to},
        "block_anchor_offsets": anchors,
        "plan_local_offsets": offsets,
        "block_stride": block_stride,
        "cached_history_frames": block_stride + 1,
        "control_fps": float(inner.control_fps),
        "action_horizon": int(inner.action_horizon),
        "plan_horizon": int(inner.plan_horizon),
        "manipulator_dim": int(inner.manipulator_action_dim),
        "num_plan_blocks": int(inner.num_plan_blocks),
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


@dataclass(frozen=True)
class MultiBlockStep:
    """一次在线请求在连续 cache 序列中的位置。"""

    sequence_index: int
    root_tick: int
    anchor_tick: int
    reset_cache: bool
    expected_frames: int
    reset_reason: str


class MultiBlockSequenceTracker:
    """强制在线请求遵守连续滚动 cache 的锚点和历史帧时序。"""

    def __init__(self, block_stride: int) -> None:
        if block_stride < 1:
            raise ValueError("block_stride 必须为正数")
        self.block_stride = int(block_stride)
        self.reset()

    def reset(self, episode_id: int | None = None) -> None:
        self.episode_id = None if episode_id is None else int(episode_id)
        self.root_tick: int | None = None
        self.anchor_tick: int | None = None
        self.sequence_index: int | None = None
        self.instruction: str | None = None
        self.request_id: int | None = None

    def advance(
        self,
        *,
        episode_id: int,
        request_id: int,
        anchor_tick: int,
        instruction: str,
        frame_count: int,
    ) -> MultiBlockStep:
        episode_id = int(episode_id)
        request_id = int(request_id)
        anchor_tick = int(anchor_tick)
        instruction = str(instruction)
        new_episode = self.root_tick is None or episode_id != self.episode_id

        if new_episode:
            sequence_index = 0
            root_tick = anchor_tick
            reset_cache = True
            expected_frames = 1
            reset_reason = "new_episode"
        else:
            assert self.anchor_tick is not None and self.sequence_index is not None
            if request_id <= int(self.request_id):
                raise ValueError(
                    f"request_id 必须严格递增: {request_id} <= {self.request_id}"
                )
            delta = anchor_tick - self.anchor_tick
            if delta != self.block_stride:
                raise ValueError(
                    "multiblock anchor 必须相隔 "
                    f"{self.block_stride} tick，实际为 {delta}"
                )
            sequence_index = self.sequence_index + 1
            root_tick = int(self.root_tick)
            reset_cache = False
            expected_frames = self.block_stride + 1
            reset_reason = "continuous_cache_continuation"
            if instruction != self.instruction:
                raise ValueError("同一连续 cache 序列内 instruction 不允许变化")

        if frame_count != expected_frames:
            raise ValueError(
                f"rolling sequence {sequence_index} 需要 {expected_frames} 帧，"
                f"实际收到 {frame_count} 帧"
            )
        self.episode_id = episode_id
        self.root_tick = root_tick
        self.anchor_tick = anchor_tick
        self.sequence_index = sequence_index
        self.instruction = instruction
        self.request_id = request_id
        return MultiBlockStep(
            sequence_index=sequence_index,
            root_tick=root_tick,
            anchor_tick=anchor_tick,
            reset_cache=reset_cache,
            expected_frames=expected_frames,
            reset_reason=reset_reason,
        )


class MultiBlockMobilePlanPolicy:
    """multiblock checkpoint 的严格缓存在线推理适配器。"""

    def __init__(self, args: argparse.Namespace, cfg: Any) -> None:
        import torch
        from evaluate_mobilemanibench_multiblock_plan import (
            _physical_predictions,
            _resolve_plan_spec,
            build_transform_and_collator,
            prepare_inference_batch,
        )
        from evaluate_mobilemanibench_plan import (
            initialize_distributed,
            reset_sampler_state,
            sample_seed,
        )
        from groot.vla.data.transform import MobilePlanTransform

        self.torch = torch
        self.model_init_seed = model_init_seed_from_config(cfg)
        self.seed = int(args.seed)
        self.num_inference_steps = int(args.num_inference_steps)
        self.low_vram = bool(args.low_vram)
        dataset_root = args.dataset_root.resolve()
        with (dataset_root / "meta" / "info.json").open("r", encoding="utf-8") as handle:
            dataset_info = json.load(handle)
        with (dataset_root / "meta" / "stats.json").open("r", encoding="utf-8") as handle:
            self.state_statistics = json.load(handle)["observation.state"]
        with args.plan_stats.open("r", encoding="utf-8") as handle:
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
        self.model_transform, self.collator = build_transform_and_collator(
            cfg, args.plan_stats
        )
        self.plan_transform = MobilePlanTransform(
            stats_path=args.plan_stats
        )
        self._physical_predictions = _physical_predictions
        self._prepare_inference_batch = prepare_inference_batch
        self.sample_seed = sample_seed
        self.block_anchors, local_offsets, self.block_stride = _resolve_plan_spec(cfg)
        self.offsets = np.asarray(local_offsets, dtype=np.int64)
        self.num_blocks = len(self.block_anchors)
        self.flow_tokens_per_block = 2 * len(self.offsets)
        inner = cfg.model.config.action_head_cfg.config
        self.manipulator_dim = int(inner.manipulator_action_dim)
        if int(self.model.action_head.action_horizon) != self.flow_tokens_per_block:
            raise ValueError(
                "checkpoint action_horizon 必须等于单块 base+EEF token 数 "
                f"{self.flow_tokens_per_block}"
            )
        self.sequence = MultiBlockSequenceTracker(self.block_stride)
        # 在线闭环跨越训练样本边界后仍保留 temporal KV。各 attention block
        # 已按 local_attn_size 截断旧键值，因此 cache 大小不会随 episode 增长。
        self.model.action_head.continuous_kv_cache = True
        if int(self.model.action_head.model.local_attn_size) <= 0:
            raise ValueError("连续 KV cache 要求有限 local_attn_size，避免显存无界增长")

    @staticmethod
    def _rgb_clip(value: Any, name: str) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
            raise ValueError(f"{name} 应为 [T,H,W,3] uint8 RGB，实际为 {array.shape}/{array.dtype}")
        if array.shape[0] < 1 or not np.isfinite(array).all():
            raise ValueError(f"{name} 为空或包含非有限值")
        return np.ascontiguousarray(array)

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
        # transformers.BatchFeature 实现 Mapping，但不是内置 dict；若只判断
        # dict，text/state/offset tensors 会留在 CPU，直到 T5/DiT 首次前向才报错。
        if isinstance(value, Mapping):
            return {key: self._batch_to_device(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._batch_to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._batch_to_device(item) for item in value)
        return value

    def _sample(self, request: dict[str, Any], step: MultiBlockStep) -> dict[str, Any]:
        head = self._rgb_clip(request["observation/head_rgb"], "head_rgb")
        wrist = self._rgb_clip(request["observation/wrist_rgb"], "wrist_rgb")
        expected_clip_shape = (step.expected_frames, *self.raw_camera_shape)
        if head.shape != expected_clip_shape or wrist.shape != expected_clip_shape:
            raise ValueError(
                "在线原始相机必须与训练数据采集分辨率一致，实际为 "
                f"{head.shape}/{wrist.shape}，期望为 {expected_clip_shape}"
            )
        state = self._state_condition(request)
        horizon = len(self.offsets)
        state_position = np.repeat(state[None, :3], self.num_blocks, axis=0)
        state_rpy = np.repeat(state[None, 3:6], self.num_blocks, axis=0)
        base = np.zeros((self.num_blocks, horizon, 4), dtype=np.float32)
        base[..., 3] = 1.0
        manipulator = np.zeros(
            (self.num_blocks, horizon, self.manipulator_dim), dtype=np.float32
        )
        # rotation6D 的单位旋转为前两行 [1,0,0, 0,1,0]。
        manipulator[..., 3] = 1.0
        manipulator[..., 7] = 1.0
        manipulator_mask = np.zeros_like(manipulator, dtype=bool)
        manipulator_mask[..., : min(10, self.manipulator_dim)] = True
        return {
            "video.head": head,
            "video.wrist": wrist,
            "state.eef_position": state_position,
            "state.eef_rotation_rpy": state_rpy,
            "annotation.task": str(request["prompt"]),
            "base_plan": base,
            "manipulator_plan": manipulator,
            "plan_valid": np.ones((self.num_blocks, horizon), dtype=bool),
            "base_dim_mask": np.ones_like(base, dtype=bool),
            "manipulator_dim_mask": manipulator_mask,
            "plan_local_offsets": self.offsets.copy(),
            "plan_time_seconds": self.offsets.astype(np.float32)
            / float(request.get("camera_fps", 30.0)),
            "block_anchor_offsets": np.asarray(self.block_anchors, dtype=np.int64),
            "global_plan_offsets": (
                np.asarray(self.block_anchors)[:, None] + self.offsets[None, :]
            ).reshape(-1),
            "block_state_valid": np.asarray(
                [True] + [False] * (self.num_blocks - 1), dtype=bool
            ),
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
        head = self._rgb_clip(request["observation/head_rgb"], "head_rgb")
        wrist = self._rgb_clip(request["observation/wrist_rgb"], "wrist_rgb")
        if head.shape != wrist.shape:
            raise ValueError("Head/Wrist live clip 形状不一致")
        if head.shape[1:] != self.raw_camera_shape:
            raise ValueError(
                f"原始相机形状必须为 {self.raw_camera_shape}，实际为 {head.shape[1:]}"
            )
        # 在推进 sequence tracker 前完成所有轻量输入校验，避免坏请求污染 cache 时序。
        self._state_condition(request)
        step = self.sequence.advance(
            episode_id=episode_id,
            request_id=int(request["request_id"]),
            anchor_tick=int(request["anchor_tick"]),
            instruction=str(request["prompt"]),
            frame_count=int(head.shape[0]),
        )
        sampler_seed = self.sample_seed(
            self.seed,
            [
                (episode_id, step.root_tick),
                (step.sequence_index, step.anchor_tick),
            ],
        )
        if step.reset_cache:
            self.reset_sampler_state(self.model.action_head, sampler_seed)
        else:
            # 连续在线序列只更新噪声 seed；language/current_start_frame、
            # temporal KV 和 cross-attention cache 全部保留。
            self.model.action_head.seed = int(sampler_seed)
        sample = self._sample(request, step)
        # _sample 已校验客户端状态与 anchor 推导值一致；这里保留同一物理状态，
        # 供逆归一化后的计划执行逐 horizon 动态检查。
        state_condition = np.asarray(request["observation/state"], dtype=np.float32)
        batch = self._prepare_inference_batch(
            sample,
            self.model_transform,
            self.collator,
            self.flow_tokens_per_block,
        )
        normalized_state = batch["state"].detach().float().cpu().numpy()[0]
        batch = self._batch_to_device(batch)
        if int(batch["images"].shape[1]) != step.expected_frames:
            raise ValueError(
                "transform 后 RGB 帧数变化: "
                f"{batch['images'].shape[1]} != {step.expected_frames}"
            )
        if int(batch["state"].shape[1]) != 1:
            raise ValueError("在线 multiblock 推理只能暴露当前一个 state block")
        moved_cached_vae = False
        if self.low_vram and not step.reset_cache:
            self.model.action_head.vae.to(device=self.device, dtype=self.torch.bfloat16)
            self.model.action_head.vae.eval()
            self.model.action_head._vae_device_ready = True
            moved_cached_vae = True
        started = time.perf_counter()
        try:
            with self.torch.inference_mode(), self.torch.autocast(
                device_type="cuda", dtype=self.torch.bfloat16
            ):
                output = self.model.get_action(batch)
        finally:
            if moved_cached_vae:
                self.model.action_head.vae.to(device="cpu")
                self.model.action_head._vae_device_ready = False
                self.torch.cuda.empty_cache()
        latency = time.perf_counter() - started
        if self.rank != 0:
            return None
        physical_base, physical_manipulator, _, _ = self._physical_predictions(
            output, self.plan_transform, self.manipulator_dim
        )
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
        training_dynamics = evaluate_training_dynamics_optional(
            self.offsets,
            physical_base,
            physical_manipulator,
            state_condition,
        )
        global_minmax_pass = bool(
            np.all(base_xy_in_training_range) and np.all(eef_xyz_in_training_range)
        )
        output_contract_pass = bool(
            global_minmax_pass
            and training_dynamics["available"]
            and training_dynamics["temporal_contract_pass"]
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
            "block_anchor_offsets": np.asarray(self.block_anchors, dtype=np.int64),
            "output_space": "physical",
            "inference_latency_s": latency,
            "checkpoint_branch": "multiblock-wam",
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
                "multiblock_mode": "continuous_rolling_cached",
                "rolling_sequence_index": step.sequence_index,
                "rollout_root_tick": step.root_tick,
                "anchor_offset_from_episode_start": int(
                    step.anchor_tick - step.root_tick
                ),
                "cache_reset": step.reset_cache,
                "cache_reset_reason": step.reset_reason,
                "input_history_frames": step.expected_frames,
                "kv_local_attention_frames": int(
                    self.model.action_head.model.local_attn_size
                ),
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
        self.sequence.reset(int(reset_info.get("episode_id", -1)))
        self.reset_sampler_state(self.model.action_head, self.seed)


class RankZeroPolicy:
    """WebSocket 只在 rank 0 监听；每次请求广播给其余模型并行 rank。"""

    def __init__(self, policy: MultiBlockMobilePlanPolicy):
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


def worker_loop(policy: MultiBlockMobilePlanPolicy) -> None:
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

    # 解析后的 stats 路径不写回 argparse 公共接口，仅供 policy 构建 transform。
    args.plan_stats = plan_stats
    policy = MultiBlockMobilePlanPolicy(args, cfg)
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
