#!/usr/bin/env python3
"""量化同一 episode 的 GT/WAM 闭环差异，并区分模型、滤波和 actuator 误差。"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def statistics(values: list[float], scale: float = 1.0) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64) * scale
    return {
        "mean": float(array.mean()),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def wrap_angle(value: float) -> float:
    return float((value + np.pi) % (2.0 * np.pi) - np.pi)


def run_metrics(path: Path) -> dict[str, Any]:
    report = read_json(path / "minival_report.json")
    ticks = read_json(path / "control_ticks.json")
    first_success = next(
        (index for index, row in enumerate(ticks) if row["info"]["task_success"]),
        None,
    )
    channels: dict[str, list[float]] = {
        "raw_to_after": [],
        "trajectory_to_after": [],
        "filtered_to_after": [],
        "actuator_to_after": [],
        "raw_to_trajectory": [],
        "raw_to_filtered": [],
    }
    for row in ticks:
        after = np.asarray(row["state_after"]["eef_position"], dtype=np.float64)
        raw = np.asarray(row["raw_wam_target"]["eef_position_world"], dtype=np.float64)
        trajectory = np.asarray(
            row["trajectory_target"]["eef_position_world"], dtype=np.float64
        )
        filtered = np.asarray(
            row["filtered_controller_target"]["eef_position_world"],
            dtype=np.float64,
        )
        actuator = np.asarray(
            row["info"]["actuator_target"]["eef_position_world"], dtype=np.float64
        )
        channels["raw_to_after"].append(float(np.linalg.norm(raw - after)))
        channels["trajectory_to_after"].append(
            float(np.linalg.norm(trajectory - after))
        )
        channels["filtered_to_after"].append(
            float(np.linalg.norm(filtered - after))
        )
        channels["actuator_to_after"].append(
            float(np.linalg.norm(actuator - after))
        )
        channels["raw_to_trajectory"].append(
            float(np.linalg.norm(raw - trajectory))
        )
        channels["raw_to_filtered"].append(
            float(np.linalg.norm(raw - filtered))
        )
    clamp_keys = (
        "base_linear_speed_clamped",
        "base_linear_accel_clamped",
        "base_yaw_speed_clamped",
        "base_yaw_accel_clamped",
        "eef_linear_speed_clamped",
        "eef_linear_accel_clamped",
        "eef_angular_speed_clamped",
        "eef_angular_accel_clamped",
    )
    return {
        "task_success": bool(report["task_success"]),
        "control_ticks": len(ticks),
        "first_success_control_index": first_success,
        "initial_state_restore_passed": bool(
            report["initial_state_restore"]["passed"]
        ),
        "success_ratio": {
            "first": float(ticks[0]["info"]["success_ratio"]),
            "last": float(ticks[-1]["info"]["success_ratio"]),
        },
        "eef_distance_cm": {
            key: statistics(value, 100.0) for key, value in channels.items()
        },
        "base_command": {
            "linear_abs_mps": statistics(
                [abs(row["command"]["base_forward_velocity"]) for row in ticks]
            ),
            "yaw_abs_rps": statistics(
                [abs(row["command"]["base_yaw_velocity"]) for row in ticks]
            ),
        },
        "clamp_counts": {
            key: int(sum(bool(row["safety_flags"].get(key)) for row in ticks))
            for key in clamp_keys
        },
    }


def model_vs_nominal_gt(
    wam_path: Path, state_infos: Path, execute_ticks: int
) -> dict[str, Any]:
    with state_infos.open("rb") as handle:
        reference = pickle.load(handle)
    base_gt = np.asarray(reference["robot_base"], dtype=np.float64)
    eef_gt = np.asarray(reference["robot_hand"], dtype=np.float64)
    plans = read_json(wam_path / "plans.json")
    ticks = read_json(wam_path / "control_ticks.json")
    request_to_plan = {int(row["request_id"]): int(row["plan_index"]) for row in plans}
    request_step: dict[int, int] = {}
    values = {"eef_m": [], "base_xy_m": [], "base_yaw_rad": []}
    first = {key: [] for key in values}
    for row in ticks:
        request_id = int(row["request_id"])
        plan_index = request_to_plan[request_id]
        step = request_step.get(request_id, 0) + 1
        request_step[request_id] = step
        frame = min(plan_index * execute_ticks + step, len(base_gt) - 1)
        raw = row["raw_wam_target"]
        base = np.asarray(raw["base_pose_world"], dtype=np.float64)
        eef = np.asarray(raw["eef_position_world"], dtype=np.float64)
        sample = {
            "eef_m": float(np.linalg.norm(eef - eef_gt[frame, :3])),
            "base_xy_m": float(np.linalg.norm(base[:2] - base_gt[frame, :2])),
            "base_yaw_rad": abs(wrap_angle(float(base[2] - base_gt[frame, 5]))),
        }
        for key, value in sample.items():
            values[key].append(value)
            if plan_index == 0:
                first[key].append(value)
    return {
        "note": "all_plans 包含闭环偏离后的 off-policy 误差；first_plan 最能隔离初始模型误差。",
        "first_plan": {
            "eef_error_cm": statistics(first["eef_m"], 100.0),
            "base_xy_error_cm": statistics(first["base_xy_m"], 100.0),
            "base_yaw_error_deg": statistics(first["base_yaw_rad"], 180.0 / np.pi),
        },
        "all_plans": {
            "eef_error_cm": statistics(values["eef_m"], 100.0),
            "base_xy_error_cm": statistics(values["base_xy_m"], 100.0),
            "base_yaw_error_deg": statistics(values["base_yaw_rad"], 180.0 / np.pi),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-output", type=Path, required=True)
    parser.add_argument("--wam-output", type=Path, required=True)
    parser.add_argument("--state-infos", type=Path, required=True)
    parser.add_argument("--execute-ticks", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "gt_control_stack": run_metrics(args.gt_output),
        "wam_closed_loop": run_metrics(args.wam_output),
        "wam_model_vs_nominal_gt": model_vs_nominal_gt(
            args.wam_output, args.state_infos, args.execute_ticks
        ),
    }
    first_model = result["wam_model_vs_nominal_gt"]["first_plan"]["eef_error_cm"]["mean"]
    filtered_tracking = result["wam_closed_loop"]["eef_distance_cm"][
        "filtered_to_after"
    ]["mean"]
    result["diagnosis"] = {
        "dominant_error": (
            "wam_model_target"
            if first_model > 2.0 * filtered_tracking
            else "controller_tracking"
        ),
        "first_plan_model_eef_error_cm": first_model,
        "filtered_controller_eef_tracking_error_cm": filtered_tracking,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(result["diagnosis"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
