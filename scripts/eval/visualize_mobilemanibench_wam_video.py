#!/usr/bin/env python3
"""Visualize a complete teacher-forced MobileManiBench WAM video rollout.

The grasp-to-manipulation transition is placed in a configurable block of the
four-block window. Every block is predicted, while only arrived ground-truth
video is written to the causal KV cache before predicting the next block.
Predicted frames are never fed back, so the resulting 6.4-second visualization
measures per-block prediction quality without closed-loop error accumulation.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

# This diagnostic runs only a handful of samples.  Eager execution avoids a
# costly one-off Text/Image/VAE TorchInductor build and remains robust on
# evaluation hosts whose CUDA compiler toolchain is unavailable.  Callers can
# explicitly set TORCHDYNAMO_DISABLE=0 to opt back into compilation.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NUM_DIT_STEPS", "16")

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from omegaconf import OmegaConf

try:
    from .evaluate_mobilemanibench_multiblock_plan import (
        TEACHER_FORCED_OPEN_LOOP_MODE,
        _index_map,
        _resolve_plan_spec,
        _resolve_stats_path,
        build_datasets,
        build_transform_and_collator,
        prepare_inference_batch,
        teacher_forced_block_observation,
    )
    from .evaluate_mobilemanibench_plan import (
        initialize_distributed,
        load_episode_tasks,
        load_model,
        read_jsonl,
        reset_sampler_state,
        resolve_episode_split,
        sample_seed,
        write_json,
    )
except ImportError:
    from evaluate_mobilemanibench_multiblock_plan import (
        TEACHER_FORCED_OPEN_LOOP_MODE,
        _index_map,
        _resolve_plan_spec,
        _resolve_stats_path,
        build_datasets,
        build_transform_and_collator,
        prepare_inference_batch,
        teacher_forced_block_observation,
    )
    from evaluate_mobilemanibench_plan import (
        initialize_distributed,
        load_episode_tasks,
        load_model,
        read_jsonl,
        reset_sampler_state,
        resolve_episode_split,
        sample_seed,
        write_json,
    )


@dataclass(frozen=True)
class TransitionCandidate:
    episode_index: int
    task: str
    sequence_root_frame: int
    target_root_frame: int
    grasp_frame: int
    object_move_frame: int
    success_frame: int | None
    episode_end_frame: int
    transition_block_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--samples-per-task", type=int, default=2)
    parser.add_argument(
        "--task",
        dest="tasks",
        action="append",
        help="Restrict selection to one task; repeat the option for multiple tasks.",
    )
    parser.add_argument(
        "--transition-block-index",
        "--history-blocks",
        dest="transition_block_index",
        type=int,
        default=2,
        help=(
            "Block index in which to place the grasp-to-manipulation "
            "transition; --history-blocks is retained as a compatibility alias."
        ),
    )
    parser.add_argument(
        "--transition-lead-ticks",
        type=int,
        default=12,
        help="Place the target root this many control ticks before object motion.",
    )
    parser.add_argument("--num-inference-steps", type=int, default=16)
    parser.add_argument("--num-dit-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Select and report transition roots without loading the checkpoint.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _dit_step_mask(num_inference_steps: int, num_dit_steps: int) -> list[bool]:
    if num_inference_steps < 1:
        raise ValueError("--num-inference-steps must be positive")
    if not 1 <= num_dit_steps <= num_inference_steps:
        raise ValueError(
            "--num-dit-steps must be in [1, --num-inference-steps], "
            f"got {num_dit_steps} for {num_inference_steps} inference steps"
        )
    selected = {
        int(round(float(index)))
        for index in np.linspace(0, num_inference_steps - 1, num=num_dit_steps)
    }
    if len(selected) != num_dit_steps:
        raise ValueError(
            f"Could not distribute {num_dit_steps} DiT calls over "
            f"{num_inference_steps} scheduler steps"
        )
    return [index in selected for index in range(num_inference_steps)]


def _phase_index_path(dataset_root: Path, split: str) -> Path:
    candidates = (
        dataset_root / f"meta/phase_index_{split}.jsonl",
        dataset_root / "meta/phase_index.jsonl",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "No phase index was found; expected one of "
        + ", ".join(str(path) for path in candidates)
    )


def _episode_phase_metadata(
    dataset_root: Path,
    split: str,
    episode_ids: set[int],
) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for row in read_jsonl(_phase_index_path(dataset_root, split)):
        episode_index = int(row["episode_index"])
        if episode_index not in episode_ids:
            continue
        current = result.setdefault(
            episode_index,
            {
                "episode_index": episode_index,
                "task": str(row["task"]),
                "grasp_frame": int(row["grasp_frame"]),
                "object_move_frame": int(row["object_move_frame"]),
                "success_frame": (
                    None
                    if row.get("success_frame") is None
                    else int(row["success_frame"])
                ),
                "episode_end_frame": int(row["end_frame"]),
                "is_success_episode": bool(row.get("is_success_episode", False)),
                "has_object_motion": bool(row.get("has_object_motion", False)),
            },
        )
        current["episode_end_frame"] = max(
            int(current["episode_end_frame"]), int(row["end_frame"])
        )
    return result


def _evenly_spaced(values: list[TransitionCandidate], count: int) -> list[TransitionCandidate]:
    if count <= 0 or len(values) <= count:
        return values
    positions = np.linspace(0, len(values) - 1, num=count)
    indices: list[int] = []
    for position in positions:
        index = int(round(float(position)))
        if index not in indices:
            indices.append(index)
    if len(indices) < count:
        indices.extend(
            index for index in range(len(values)) if index not in indices
        )
    return [values[index] for index in indices[:count]]


def select_transition_candidates(
    *,
    dataset_root: Path,
    split: str,
    episode_ids: set[int],
    episode_tasks: Mapping[int, str],
    root_index_map: Mapping[tuple[int, int], int],
    block_stride: int,
    num_plan_blocks: int,
    transition_block_index: int,
    transition_lead_ticks: int,
    samples_per_task: int,
    requested_tasks: set[str] | None,
) -> tuple[list[TransitionCandidate], dict[str, int]]:
    if not 0 <= transition_block_index < num_plan_blocks:
        raise ValueError(
            f"--transition-block-index must be in [0,{num_plan_blocks - 1}], "
            f"got {transition_block_index}"
        )
    if transition_lead_ticks < 1:
        raise ValueError("--transition-lead-ticks must be positive")
    if samples_per_task < 1:
        raise ValueError("--samples-per-task must be positive")

    phase_metadata = _episode_phase_metadata(dataset_root, split, episode_ids)
    grouped: dict[str, list[TransitionCandidate]] = {}
    rejection_counts: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejection_counts[reason] = rejection_counts.get(reason, 0) + 1

    for episode_index, row in sorted(phase_metadata.items()):
        if not row["is_success_episode"]:
            reject("not_success")
            continue
        if not row["has_object_motion"]:
            reject("no_object_motion")
            continue
        object_move = int(row["object_move_frame"])
        grasp = int(row["grasp_frame"])
        target_root = max(grasp, object_move - transition_lead_ticks)
        if not grasp <= target_root < object_move:
            reject("not_grasp_to_manipulation")
            continue
        if target_root + block_stride > int(row["episode_end_frame"]):
            reject("incomplete_future_block")
            continue
        sequence_root = target_root - transition_block_index * block_stride
        if sequence_root < 0:
            reject("insufficient_history")
            continue
        if (episode_index, sequence_root) not in root_index_map:
            reject("missing_dataset_root")
            continue
        task = episode_tasks.get(episode_index, str(row["task"]))
        if requested_tasks is not None and task not in requested_tasks:
            continue
        grouped.setdefault(task, []).append(
            TransitionCandidate(
                episode_index=episode_index,
                task=task,
                sequence_root_frame=sequence_root,
                target_root_frame=target_root,
                grasp_frame=grasp,
                object_move_frame=object_move,
                success_frame=row["success_frame"],
                episode_end_frame=int(row["episode_end_frame"]),
                transition_block_index=transition_block_index,
            )
        )

    selected: list[TransitionCandidate] = []
    for task in sorted(grouped):
        candidates = sorted(
            grouped[task],
            key=lambda value: (value.episode_index, value.target_root_frame),
        )
        selected.extend(_evenly_spaced(candidates, samples_per_task))
    if not selected:
        raise ValueError(
            "No valid grasp-to-manipulation visualization roots were found; "
            f"rejections={rejection_counts}"
        )
    return selected, rejection_counts


def _slice_video_fields(
    sample: Mapping[str, Any], start: int, stop: int
) -> dict[str, Any]:
    result = dict(sample)
    found = False
    for key, value in sample.items():
        if not str(key).startswith("video."):
            continue
        found = True
        if int(value.shape[0]) < stop:
            raise ValueError(
                f"{key} has {value.shape[0]} frames but [{start},{stop}) was requested"
            )
        result[key] = value[start:stop]
    if not found:
        raise KeyError("Sample has no video.* fields")
    return result


def _images_to_uint8(images: Any) -> np.ndarray:
    if isinstance(images, torch.Tensor):
        tensor = images.detach().float().cpu()
    else:
        tensor = torch.as_tensor(np.asarray(images)).float()
    if tensor.ndim != 4 or tensor.shape[-1] != 3:
        raise ValueError(f"Expected THWC images, got {tuple(tensor.shape)}")
    source = images.dtype if isinstance(images, torch.Tensor) else np.asarray(images).dtype
    if source == torch.uint8 or source == np.uint8:
        tensor = tensor.clamp(0, 255)
    elif float(tensor.min()) >= -1.01 and float(tensor.max()) <= 1.01:
        if float(tensor.min()) < -0.01:
            tensor = (tensor + 1.0) * 127.5
        else:
            tensor = tensor * 255.0
    else:
        tensor = tensor.clamp(0, 255)
    return tensor.round().byte().numpy()


def _resize_frames(frames: np.ndarray, height: int, width: int) -> np.ndarray:
    if tuple(frames.shape[1:3]) == (height, width):
        return frames
    tensor = torch.as_tensor(frames).permute(0, 3, 1, 2).float()
    resized = F.interpolate(
        tensor, size=(height, width), mode="bilinear", align_corners=False
    )
    return (
        resized.permute(0, 2, 3, 1)
        .round()
        .clamp(0, 255)
        .byte()
        .numpy()
    )


def _model_video_tensor(action_head: Any, images: torch.Tensor) -> torch.Tensor:
    videos = images
    if not isinstance(videos, torch.Tensor):
        videos = torch.as_tensor(videos)
    videos = videos.to(device=action_head._device)
    videos = videos.permute(0, 4, 1, 2, 3)
    if videos.dtype == torch.uint8:
        videos = videos.float() / 255.0
        batch, channels, time, height, width = videos.shape
        flat = videos.permute(0, 2, 1, 3, 4).reshape(
            batch * time, channels, height, width
        )
        flat = action_head.normalize_video(flat)
        videos = flat.reshape(batch, time, channels, height, width).permute(
            0, 2, 1, 3, 4
        )
    target_height = getattr(action_head.config, "target_video_height", None)
    target_width = getattr(action_head.config, "target_video_width", None)
    if target_height is not None and target_width is not None:
        batch, channels, time, height, width = videos.shape
        if (height, width) != (int(target_height), int(target_width)):
            videos = F.interpolate(
                videos.permute(0, 2, 1, 3, 4).reshape(
                    batch * time, channels, height, width
                ),
                size=(int(target_height), int(target_width)),
                mode="bilinear",
                align_corners=False,
            ).reshape(
                batch, time, channels, int(target_height), int(target_width)
            ).permute(0, 2, 1, 3, 4)
    return videos.to(dtype=torch.bfloat16)


def _encode_video_latents(action_head: Any, images: torch.Tensor) -> torch.Tensor:
    videos = _model_video_tensor(action_head, images)
    encoded = action_head.vae.encode(
        videos,
        tiled=action_head.tiled,
        tile_size=(action_head.tile_size_height, action_head.tile_size_width),
        tile_stride=(
            action_head.tile_stride_height,
            action_head.tile_stride_width,
        ),
    )
    return encoded.detach()


def _decode_prediction(
    action_head: Any,
    prediction_latents: torch.Tensor,
    gt_prefix_images: torch.Tensor,
    future_frame_count: int,
) -> tuple[np.ndarray, int, int]:
    """Decode one block with the complete clean causal VAE prefix.

    Wan's temporal VAE treats latent zero specially: it is decoded with
    ``first_chunk=True`` and represents the single initial RGB frame, while
    every later latent represents four frames.  A later anchor latent therefore
    cannot be decoded as a standalone first latent.  Encode every arrived GT
    frame from the sequence root, append only this block's predicted latents,
    decode the full sequence, and retain the final block.
    """
    predicted = prediction_latents.detach()
    predicted_per_block = int(action_head.num_frame_per_block)
    if int(predicted.shape[2]) == predicted_per_block + 1:
        # Block zero includes its conditioning image latent in ``video_pred``.
        # Replace that copy with the clean prefix below so all blocks follow the
        # same decode path.
        predicted = predicted[:, :, -predicted_per_block:]
    elif int(predicted.shape[2]) != predicted_per_block:
        raise ValueError(
            f"Unexpected video prediction latent shape {tuple(predicted.shape)}"
        )

    prefix_latents = _encode_video_latents(action_head, gt_prefix_images)
    prefix_frames = int(gt_prefix_images.shape[1])
    expected_prefix_latents = 1 + (prefix_frames - 1) // 4
    if int(prefix_latents.shape[2]) != expected_prefix_latents:
        raise ValueError(
            "GT prefix encoded to an unexpected temporal length: "
            f"frames={prefix_frames}, expected_latents={expected_prefix_latents}, "
            f"actual_latents={prefix_latents.shape[2]}"
        )
    latents = torch.cat([prefix_latents, predicted], dim=2)
    decoded = action_head.vae.decode(
        latents,
        tiled=action_head.tiled,
        tile_size=(action_head.tile_size_height, action_head.tile_size_width),
        tile_stride=(
            action_head.tile_stride_height,
            action_head.tile_stride_width,
        ),
    )
    frames = decoded[0].permute(1, 2, 3, 0)
    frames = ((frames.float() + 1.0) * 127.5).clamp(0, 255)
    frames = frames.byte().cpu().numpy()
    if len(frames) < future_frame_count:
        raise ValueError(
            f"VAE decoded {len(frames)} frames, expected at least {future_frame_count}"
        )
    return (
        frames[-future_frame_count:],
        int(prefix_latents.shape[2]),
        int(latents.shape[2]),
    )


def _labelled_comparison(gt: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    if len(gt) != len(prediction):
        raise ValueError("GT and prediction must contain the same number of frames")
    height, width = gt.shape[1:3]
    # The decoded frame is 160 px high; a 32 px header keeps the composed
    # 192 px frame codec-aligned without ImageIO silently resizing it.
    header_height = 32
    font = ImageFont.load_default()
    result: list[np.ndarray] = []
    for index, (gt_frame, pred_frame) in enumerate(zip(gt, prediction)):
        canvas = Image.new("RGB", (2 * width, height + header_height), "black")
        canvas.paste(Image.fromarray(gt_frame), (0, header_height))
        canvas.paste(Image.fromarray(pred_frame), (width, header_height))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, 7), f"GT future  frame {index + 1}", fill="white", font=font)
        draw.text(
            (width + 6, 7),
            f"WAM prediction  frame {index + 1}",
            fill="white",
            font=font,
        )
        result.append(np.asarray(canvas))
    return np.stack(result)


def _save_video(path: Path, frames: np.ndarray, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(
        path,
        list(frames),
        fps=fps,
        codec="libx264",
        quality=9,
        macro_block_size=None,
    )


def visualize_candidate(
    *,
    candidate: TransitionCandidate,
    ordinal: int,
    args: argparse.Namespace,
    model: Any,
    dataset: Any,
    root_index_map: Mapping[tuple[int, int], int],
    model_transform: Any,
    collator: Any,
    anchors: list[int],
    local_offsets: list[int],
    block_stride: int,
    video_sample_stride: int,
    video_fps: float,
    output_dir: Path,
) -> dict[str, Any]:
    action_head = model.action_head
    sample_dir = output_dir / (
        f"{candidate.task.replace(' ', '_')}_"
        f"ep{candidate.episode_index:06d}_t{candidate.target_root_frame:06d}"
    )
    if sample_dir.exists() and not args.overwrite:
        print(f"[skip] exists: {sample_dir}", flush=True)
        return {**asdict(candidate), "output_dir": str(sample_dir), "skipped": True}
    sample_dir.mkdir(parents=True, exist_ok=True)

    dataset_index = root_index_map[
        (candidate.episode_index, candidate.sequence_root_frame)
    ]
    root = dataset[dataset_index]
    flow_tokens_per_block = 2 * len(local_offsets)
    future_frame_count = block_stride // video_sample_stride
    predicted_blocks: list[np.ndarray] = []
    gt_blocks: list[np.ndarray] = []
    latent_blocks: dict[int, torch.Tensor] = {}
    block_rows: list[dict[str, Any]] = []
    fps = float(video_fps)

    full_sample_count = (
        int(anchors[-1]) // video_sample_stride + future_frame_count + 1
    )
    history_raw = _slice_video_fields(root, 0, full_sample_count)
    history_batch = prepare_inference_batch(
        history_raw,
        model_transform,
        collator,
        flow_tokens_per_block,
    )
    gt_window_images = history_batch["images"]
    if int(gt_window_images.shape[1]) != full_sample_count:
        raise ValueError(
            f"Expected {full_sample_count} GT window frames, "
            f"got {gt_window_images.shape[1]}"
        )
    history_frames = _images_to_uint8(gt_window_images[0])

    for block_index in range(len(anchors)):
        raw_observation = teacher_forced_block_observation(
            root,
            block_index,
            anchors,
            block_stride,
            video_sample_stride,
        )
        inference_seed = sample_seed(
            args.seed,
            [
                (candidate.episode_index, candidate.sequence_root_frame),
                (block_index, candidate.sequence_root_frame + anchors[block_index]),
            ],
        )
        torch.manual_seed(inference_seed)
        torch.cuda.manual_seed_all(inference_seed)
        if block_index == 0:
            reset_sampler_state(action_head, inference_seed)
        else:
            action_head.seed = int(inference_seed)
        batch = prepare_inference_batch(
            raw_observation,
            model_transform,
            collator,
            flow_tokens_per_block,
        )
        expected_frames = 1 if block_index == 0 else future_frame_count + 1
        if int(batch["images"].shape[1]) != expected_frames:
            raise ValueError(
                f"Block {block_index} expected {expected_frames} input frames, "
                f"got {batch['images'].shape[1]}"
            )
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            output = model.lazy_joint_video_action_causal(batch)
        prediction_latents = output["video_pred"].detach()
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            anchor_sample_index = (
                int(anchors[block_index]) // video_sample_stride
            )
            gt_prefix_images = gt_window_images[:, : anchor_sample_index + 1]
            prediction, prefix_latent_count, decode_latent_count = (
                _decode_prediction(
                    action_head,
                    prediction_latents,
                    gt_prefix_images,
                    future_frame_count,
                )
            )

        gt_with_anchor = _images_to_uint8(
            gt_window_images[
                0,
                anchor_sample_index : anchor_sample_index + future_frame_count + 1,
            ]
        )
        gt_future = _resize_frames(
            gt_with_anchor[-future_frame_count:],
            int(prediction.shape[1]),
            int(prediction.shape[2]),
        )
        predicted_blocks.append(prediction)
        gt_blocks.append(gt_future)
        latent_blocks[block_index] = prediction_latents.float().cpu()

        block_prefix = f"block_{block_index:02d}"
        _save_video(sample_dir / f"{block_prefix}_gt.mp4", gt_future, fps)
        _save_video(sample_dir / f"{block_prefix}_pred.mp4", prediction, fps)
        _save_video(
            sample_dir / f"{block_prefix}_comparison.mp4",
            _labelled_comparison(gt_future, prediction),
            fps,
        )
        block_rows.append(
            {
                "block_index": block_index,
                "anchor_tick": int(anchors[block_index]),
                "history_source": "ground_truth",
                "prediction_fed_back": False,
                "frame_count": future_frame_count,
                "gt_prefix_frame_count": int(gt_prefix_images.shape[1]),
                "gt_prefix_latent_count": prefix_latent_count,
                "decode_latent_count": decode_latent_count,
                "vae_decode_context": "full_gt_prefix",
            }
        )
        del output, prediction_latents, batch

    prediction = np.concatenate(predicted_blocks, axis=0)
    gt_future = np.concatenate(gt_blocks, axis=0)
    history_frames = _resize_frames(
        history_frames, int(prediction.shape[1]), int(prediction.shape[2])
    )
    comparison = _labelled_comparison(gt_future, prediction)

    _save_video(sample_dir / "history.mp4", history_frames, fps)
    _save_video(sample_dir / "gt.mp4", gt_future, fps)
    _save_video(sample_dir / "pred.mp4", prediction, fps)
    _save_video(sample_dir / "comparison.mp4", comparison, fps)
    imageio.imwrite(sample_dir / "input.png", history_frames[0])
    torch.save(latent_blocks, sample_dir / "video_pred_latents.pt")

    metadata = {
        **asdict(candidate),
        "ordinal": ordinal,
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "split": args.split,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "num_dit_steps": args.num_dit_steps,
        "block_stride": block_stride,
        "num_prediction_blocks": len(anchors),
        "transition_block_index": candidate.transition_block_index,
        "video_sample_stride": video_sample_stride,
        "video_fps": fps,
        "prediction_duration_seconds": len(prediction) / fps,
        "future_control_offsets": list(
            range(video_sample_stride, block_stride + 1, video_sample_stride)
        ),
        "future_frame_count_per_block": future_frame_count,
        "total_future_frame_count": len(prediction),
        "future_leakage": False,
        "history_source": "ground_truth_per_block",
        "prediction_fed_back": False,
        "vae_decode_context": "full_gt_prefix",
        "blocks": block_rows,
        "selection": "grasp_to_manipulation_transition",
        "output_dir": str(sample_dir),
        "skipped": False,
    }
    write_json(sample_dir / "metadata.json", metadata)
    print(
        f"[video] {ordinal}: task={candidate.task!r}, "
        f"episode={candidate.episode_index}, transition_t={candidate.target_root_frame}, "
        f"blocks={len(anchors)}, duration={len(prediction) / fps:.2f}s "
        f"-> {sample_dir}",
        flush=True,
    )
    return metadata


def main() -> int:
    args = parse_args()
    dit_step_mask = _dit_step_mask(
        args.num_inference_steps,
        args.num_dit_steps,
    )
    os.environ["NUM_DIT_STEPS"] = str(args.num_dit_steps)
    checkpoint = args.checkpoint.resolve()
    dataset_root = args.dataset_root.resolve()
    config_path = checkpoint / "experiment_cfg/conf.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    cfg = OmegaConf.load(config_path)
    anchors, local_offsets, block_stride = _resolve_plan_spec(cfg)
    video_sample_stride = int(cfg.get("video_sample_stride", 1))
    video_fps = float(cfg.get("video_fps", 1.0))
    if block_stride % video_sample_stride:
        raise ValueError("block_stride must be divisible by video_sample_stride")
    stats_path = _resolve_stats_path(
        dataset_root,
        cfg,
        anchors,
        local_offsets,
        require_existing=True,
    )
    datasets = build_datasets(
        dataset_root,
        cfg,
        anchors,
        local_offsets,
        block_stride,
        TEACHER_FORCED_OPEN_LOOP_MODE,
    )
    dataset = datasets["root"]
    root_index_map = _index_map(dataset)
    episode_ids, split_source = resolve_episode_split(dataset_root, args.split)
    episode_tasks = load_episode_tasks(dataset_root)
    candidates, rejection_counts = select_transition_candidates(
        dataset_root=dataset_root,
        split=args.split,
        episode_ids=episode_ids,
        episode_tasks=episode_tasks,
        root_index_map=root_index_map,
        block_stride=block_stride,
        num_plan_blocks=len(anchors),
        transition_block_index=args.transition_block_index,
        transition_lead_ticks=args.transition_lead_ticks,
        samples_per_task=args.samples_per_task,
        requested_tasks=(None if not args.tasks else set(args.tasks)),
    )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else checkpoint / f"wam_video_rollouts_{args.split}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_metadata = {
        "checkpoint": str(checkpoint),
        "dataset_root": str(dataset_root),
        "split": args.split,
        "split_source": split_source,
        "transition_block_index": args.transition_block_index,
        "transition_lead_ticks": args.transition_lead_ticks,
        "samples_per_task": args.samples_per_task,
        "tasks": args.tasks,
        "block_stride": block_stride,
        "video_sample_stride": video_sample_stride,
        "num_prediction_blocks": len(anchors),
        "num_inference_steps": args.num_inference_steps,
        "num_dit_steps": args.num_dit_steps,
        "selected": [asdict(value) for value in candidates],
        "rejection_counts": rejection_counts,
    }
    write_json(output_dir / "selection.json", selection_metadata)
    print(
        json.dumps(selection_metadata, indent=2, ensure_ascii=False),
        flush=True,
    )
    if args.inspect_only:
        print(f"Selection inspection saved to {output_dir / 'selection.json'}")
        return 0

    device, mesh, rank, world_size = initialize_distributed()
    if world_size != 1 or rank != 0:
        raise ValueError(
            "Video visualization intentionally runs on one GPU; launch it with "
            "python rather than multi-process torchrun"
        )
    # The shared evaluator validates against the checkpoint's default 16-entry
    # DiT mask while loading.  The sampler itself supports arbitrary UniPC step
    # counts, so load with that known-safe default and install this visualizer's
    # requested schedule immediately afterwards.
    model, cfg = load_model(
        checkpoint,
        device,
        mesh,
        min(args.num_inference_steps, 16),
    )
    model.action_head.num_inference_steps = args.num_inference_steps
    model.action_head.dynamic_cache_schedule = False
    model.action_head.dit_step_mask = dit_step_mask
    print(
        f"Configured {args.num_dit_steps} actual DiT calls over "
        f"{args.num_inference_steps} scheduler steps.",
        flush=True,
    )
    model_transform, collator = build_transform_and_collator(cfg, stats_path)

    rows: list[dict[str, Any]] = []
    for ordinal, candidate in enumerate(candidates, start=1):
        rows.append(
            visualize_candidate(
                candidate=candidate,
                ordinal=ordinal,
                args=args,
                model=model,
                dataset=dataset,
                root_index_map=root_index_map,
                model_transform=model_transform,
                collator=collator,
                anchors=anchors,
                local_offsets=local_offsets,
                block_stride=block_stride,
                video_sample_stride=video_sample_stride,
                video_fps=video_fps,
                output_dir=output_dir,
            )
        )
    write_json(output_dir / "summary.json", {"samples": rows})
    print(f"Saved {len(rows)} WAM video visualizations to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
