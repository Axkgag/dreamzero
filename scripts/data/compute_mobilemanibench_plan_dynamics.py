#!/usr/bin/env python3
"""统计 MobileManiBench 计划在不同时间 offset 下的真实运动分布。

该统计用于 WAM G1 运行时 strict temporal-dynamics 门禁，不参与计划归一化。
输入必须是按 episode 划分的 LeRobot parquet 数据，统计范围默认读取
``meta/plan_splits.json`` 的 train split。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


METRIC_NAMES = (
    "eef_translation_from_anchor_m",
    "eef_rotation_from_anchor_rad",
    "base_translation_from_anchor_m",
    "base_abs_yaw_from_anchor_rad",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--offsets", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="仅用于快速调试；正式统计应省略该参数。",
    )
    return parser.parse_args()


def euler_rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """将 XYZ fixed-axis RPY 转为旋转矩阵。"""
    rpy = np.asarray(rpy, dtype=np.float64)
    roll, pitch, yaw = np.moveaxis(rpy, -1, 0)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    result = np.empty(rpy.shape[:-1] + (3, 3), dtype=np.float64)
    result[..., 0, 0] = cy * cp
    result[..., 0, 1] = cy * sp * sr - sy * cr
    result[..., 0, 2] = cy * sp * cr + sy * sr
    result[..., 1, 0] = sy * cp
    result[..., 1, 1] = sy * sp * sr + cy * cr
    result[..., 1, 2] = sy * sp * cr - cy * sr
    result[..., 2, 0] = -sp
    result[..., 2, 1] = cp * sr
    result[..., 2, 2] = cp * cr
    return result


def rotation_angle(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    relative = np.einsum("...ji,...jk->...ik", first, second)
    cosine = np.clip(
        (np.trace(relative, axis1=-2, axis2=-1) - 1.0) * 0.5,
        -1.0,
        1.0,
    )
    return np.arccos(cosine)


def episode_path(dataset_root: Path, info: dict, episode_index: int) -> Path:
    relative = info["data_path"].format(
        episode_chunk=episode_index // int(info["chunks_size"]),
        episode_index=episode_index,
    )
    return dataset_root / relative


def trajectory_columns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(
        path,
        columns=["observation.base.world", "observation.eef.world"],
    )
    base = np.stack(table["observation.base.world"].to_pylist()).astype(
        np.float64, copy=False
    )
    eef = np.stack(table["observation.eef.world"].to_pylist()).astype(
        np.float64, copy=False
    )
    if base.ndim != 2 or eef.ndim != 2 or base.shape[1] < 6 or eef.shape[1] < 6:
        raise ValueError(f"轨迹 pose 字段形状错误: {path}: {base.shape}/{eef.shape}")
    if len(base) != len(eef) or not np.isfinite(base[:, :6]).all() or not np.isfinite(eef[:, :6]).all():
        raise ValueError(f"轨迹 pose 长度不一致或包含非有限值: {path}")
    return base, eef


def append_episode_metrics(
    storage: dict[int, dict[str, list[np.ndarray]]],
    base: np.ndarray,
    eef: np.ndarray,
    offsets: list[int],
) -> None:
    base_rotation = euler_rpy_to_matrix(base[:, 3:6])
    eef_rotation = euler_rpy_to_matrix(eef[:, 3:6])
    for offset in offsets:
        if len(base) <= offset:
            continue
        anchor_base_rotation = base_rotation[:-offset]
        future_base_rotation = base_rotation[offset:]
        base_delta_world = base[offset:, :3] - base[:-offset, :3]
        base_delta_local = np.einsum(
            "...ji,...j->...i", anchor_base_rotation, base_delta_world
        )
        base_relative_rotation = np.einsum(
            "...ji,...jk->...ik", anchor_base_rotation, future_base_rotation
        )
        base_yaw = np.arctan2(
            base_relative_rotation[..., 1, 0],
            base_relative_rotation[..., 0, 0],
        )
        values = {
            "eef_translation_from_anchor_m": np.linalg.norm(
                eef[offset:, :3] - eef[:-offset, :3], axis=-1
            ),
            "eef_rotation_from_anchor_rad": rotation_angle(
                eef_rotation[:-offset], eef_rotation[offset:]
            ),
            "base_translation_from_anchor_m": np.linalg.norm(
                base_delta_local[:, :2], axis=-1
            ),
            "base_abs_yaw_from_anchor_rad": np.abs(base_yaw),
        }
        for name, value in values.items():
            storage[offset][name].append(value)


def summarize(values: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(values.size),
        "median": float(np.quantile(values, 0.5)),
        "p90": float(np.quantile(values, 0.9)),
        "p99": float(np.quantile(values, 0.99)),
        "p999": float(np.quantile(values, 0.999)),
        "max": float(np.max(values)),
    }


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    offsets = sorted(set(int(value) for value in args.offsets))
    if not offsets or offsets[0] <= 0:
        raise ValueError("offsets 必须是非空正整数列表")

    with (dataset_root / "meta/info.json").open("r", encoding="utf-8") as handle:
        info = json.load(handle)
    split_path = dataset_root / "meta/plan_splits.json"
    with split_path.open("r", encoding="utf-8") as handle:
        split_manifest = json.load(handle)
    episode_indices = [
        int(value)
        for value in split_manifest["splits"][args.split]["episode_indices"]
    ]
    if args.max_episodes is not None:
        episode_indices = episode_indices[: int(args.max_episodes)]

    storage: dict[int, dict[str, list[np.ndarray]]] = {
        offset: defaultdict(list) for offset in offsets
    }
    for ordinal, episode_index in enumerate(episode_indices, start=1):
        path = episode_path(dataset_root, info, episode_index)
        if not path.is_file():
            raise FileNotFoundError(path)
        base, eef = trajectory_columns(path)
        append_episode_metrics(storage, base, eef, offsets)
        if ordinal % 250 == 0 or ordinal == len(episode_indices):
            print(f"processed {ordinal}/{len(episode_indices)} episodes", flush=True)

    per_offset = []
    for offset in offsets:
        row: dict[str, object] = {
            "offset": offset,
            "seconds": offset / float(info["fps"]),
        }
        for name in METRIC_NAMES:
            chunks = storage[offset][name]
            if not chunks:
                raise ValueError(f"offset={offset} 没有有效样本")
            row[name] = summarize(np.concatenate(chunks))
        per_offset.append(row)

    report = {
        "dataset_root": str(dataset_root),
        "split": args.split,
        "split_manifest": str(split_path),
        "sampled_episodes": len(episode_indices),
        "requested_max_episodes": args.max_episodes,
        "control_fps": float(info["fps"]),
        "offsets": offsets,
        "per_offset": per_offset,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
