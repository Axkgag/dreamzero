"""用训练轨迹分布检查 WAM 计划的逐 offset 动态合理性。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import rotation6d_rows_to_matrix, rpy_to_matrix


DEFAULT_STATS_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "mobilemanibench_g1_plan_dynamics.json"
)


def _rotation_angle(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    relative = first @ np.swapaxes(second, -1, -2)
    cosine = np.clip(
        (np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    return np.arccos(cosine)


def evaluate_plan_dynamics(
    target_tick_offsets: Any,
    base_plan: Any,
    manipulator_plan: Any,
    state_condition: Any,
    *,
    stats_path: Path | None = None,
    quantile: str = "p999",
    margin: float = 1.25,
) -> dict[str, Any]:
    """比较预测计划与训练轨迹的同 horizon 位移/转角分布。

    阈值取训练集指定分位数乘以 margin。检查使用投影后的旋转矩阵，但不会
    修改模型输出；rotation6D 原始模长/正交性由另一道几何门禁负责。
    """
    if margin <= 0.0:
        raise ValueError("动态阈值 margin 必须为正数")
    path = (stats_path or DEFAULT_STATS_PATH).resolve()
    with path.open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    by_offset = {int(item["offset"]): item for item in stats["per_offset"]}

    offsets = np.asarray(target_tick_offsets, dtype=np.int64)
    base = np.asarray(base_plan, dtype=np.float64)
    manipulator = np.asarray(manipulator_plan, dtype=np.float64)
    state = np.asarray(state_condition, dtype=np.float64)
    if base.ndim == 3 and base.shape[0] == 1:
        base = base[0]
    if manipulator.ndim == 3 and manipulator.shape[0] == 1:
        manipulator = manipulator[0]
    if offsets.ndim != 1 or base.shape != (len(offsets), 4):
        raise ValueError(f"动态检查 Base/offset 形状错误: {base.shape}/{offsets.shape}")
    if manipulator.ndim != 2 or manipulator.shape[0] != len(offsets) or manipulator.shape[1] < 9:
        raise ValueError(f"动态检查 EEF 计划形状错误: {manipulator.shape}")
    if state.shape != (6,) or not (
        np.isfinite(base).all()
        and np.isfinite(manipulator).all()
        and np.isfinite(state).all()
    ):
        raise ValueError("动态检查输入必须为有限值，state 形状必须为 [6]")
    missing = [int(offset) for offset in offsets if int(offset) not in by_offset]
    if missing:
        raise ValueError(f"动态统计缺少 plan offsets: {missing}")

    eef_translation = np.linalg.norm(manipulator[:, :3] - state[:3], axis=-1)
    target_rotation = rotation6d_rows_to_matrix(manipulator[:, 3:9])
    current_rotation = np.broadcast_to(rpy_to_matrix(state[3:6]), target_rotation.shape)
    eef_rotation = _rotation_angle(target_rotation, current_rotation)
    base_translation = np.linalg.norm(base[:, :2], axis=-1)
    base_yaw = np.abs(np.arctan2(base[:, 2], base[:, 3]))

    names = {
        "eef_translation_from_anchor_m": eef_translation,
        "eef_rotation_from_anchor_rad": eef_rotation,
        "base_translation_from_anchor_m": base_translation,
        "base_abs_yaw_from_anchor_rad": base_yaw,
    }
    report: dict[str, Any] = {
        "source": str(path),
        "sampled_episodes": int(stats["sampled_episodes"]),
        "quantile": quantile,
        "margin": float(margin),
        "target_tick_offsets": offsets,
    }
    all_pass = True
    for name, actual in names.items():
        try:
            limit = np.asarray(
                [float(by_offset[int(offset)][name][quantile]) * margin for offset in offsets],
                dtype=np.float64,
            )
        except KeyError as error:
            raise ValueError(f"动态统计缺少字段 {name}/{quantile}") from error
        passed = actual <= limit
        all_pass = all_pass and bool(np.all(passed))
        report[name] = {
            "actual": actual,
            "limit": limit,
            "pass": passed,
        }
    report["temporal_contract_pass"] = all_pass
    return report
