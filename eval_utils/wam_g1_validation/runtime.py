"""阶段 5 开环、阶段 6 低风险闭环和阶段 7 随机评估的执行逻辑。"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .clients import AsyncLatestOnlyPlanner, WamClient
from .contracts import (
    CameraContract,
    ControlCommand,
    PlanRequest,
    RobotState,
    SafetyConfig,
    TaskSpec,
    WamPlan,
)
from .dynamics import evaluate_plan_dynamics
from .geometry import (
    interpolate_rotation,
    limit_norm,
    matrix_to_rpy,
    matrix_to_rotation6d_rows,
    plan_targets_world,
    pose_world_to_base,
    rotation6d_rows_to_matrix,
    so3_error_vector,
    wrap_angle,
    yaw_matrix,
)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_value(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def percentile(values: list[float], quantile: float) -> float | None:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(np.quantile(finite, quantile)) if finite.size else None


def root_mean_square(values: list[float]) -> float | None:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(np.sqrt(np.mean(np.square(finite)))) if finite.size else None


def _pchip_path(
    knot_ticks: np.ndarray,
    knot_values: np.ndarray,
    query_ticks: np.ndarray,
) -> np.ndarray:
    """不依赖 scipy 的 shape-preserving cubic Hermite 轨迹。

    轨迹严格经过 offset=0 和所有 WAM waypoint；相邻斜率反号时将结点
    导数置零，避免普通三次样条在短时域 waypoint 附近产生过冲。
    """
    ticks = np.asarray(knot_ticks, dtype=np.float64)
    values = np.asarray(knot_values, dtype=np.float64)
    queries = np.asarray(query_ticks, dtype=np.float64)
    if ticks.ndim != 1 or len(ticks) != len(values) or len(ticks) < 2:
        raise ValueError("PCHIP 至少需要两个严格递增结点")
    if np.any(np.diff(ticks) <= 0.0):
        raise ValueError("PCHIP knot ticks 必须严格递增")
    squeeze = values.ndim == 1
    if squeeze:
        values = values[:, None]
    h = np.diff(ticks)
    secant = np.diff(values, axis=0) / h[:, None]
    slopes = np.zeros_like(values)
    slopes[0] = secant[0]
    slopes[-1] = secant[-1]
    for index in range(1, len(values) - 1):
        left = secant[index - 1]
        right = secant[index]
        same_sign = left * right > 0.0
        w1 = 2.0 * h[index] + h[index - 1]
        w2 = h[index] + 2.0 * h[index - 1]
        harmonic = (w1 + w2) / (
            w1 / np.where(np.abs(left) > 1e-12, left, 1.0)
            + w2 / np.where(np.abs(right) > 1e-12, right, 1.0)
        )
        slopes[index] = np.where(same_sign, harmonic, 0.0)

    result = np.empty((len(queries), values.shape[1]), dtype=np.float64)
    for output_index, tick in enumerate(queries):
        if tick <= ticks[0]:
            result[output_index] = values[0]
            continue
        if tick >= ticks[-1]:
            result[output_index] = values[-1]
            continue
        right = int(np.searchsorted(ticks, tick, side="right"))
        left = right - 1
        interval = ticks[right] - ticks[left]
        u = (tick - ticks[left]) / interval
        u2 = u * u
        u3 = u2 * u
        result[output_index] = (
            (2.0 * u3 - 3.0 * u2 + 1.0) * values[left]
            + (u3 - 2.0 * u2 + u) * interval * slopes[left]
            + (-2.0 * u3 + 3.0 * u2) * values[right]
            + (u3 - u2) * interval * slopes[right]
        )
    return result[:, 0] if squeeze else result


def _rotation_vector_between(target: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """返回从 actual 到 target 的 world-frame axis-angle 向量。"""
    relative = np.asarray(target, dtype=np.float64) @ np.asarray(
        actual, dtype=np.float64
    ).T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)
    vector = np.asarray(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ],
        dtype=np.float64,
    )
    sine = float(np.sin(angle))
    if abs(sine) < 1e-6:
        # 计划相邻旋转不会接近 pi；该分支只作数值兜底。
        return so3_error_vector(target, actual)
    return vector * (0.5 * angle / sine)


def _apply_rotation_vector(rotation: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """在 world frame 将 axis-angle 增量左乘到当前旋转。"""
    vector = np.asarray(vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.asarray(rotation, dtype=np.float64).copy()
    axis = vector / angle
    skew = np.asarray(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    delta = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
    return delta @ np.asarray(rotation, dtype=np.float64)


class G1Environment(Protocol):
    """Isaac 进程需要实现的最小 RPC/适配器接口。"""

    def reset(self, task: TaskSpec) -> RobotState: ...

    def get_rgb(self) -> tuple[np.ndarray, np.ndarray]: ...

    def state_condition(self) -> np.ndarray: ...

    def step(self, command: ControlCommand) -> tuple[RobotState, dict[str, Any]]: ...

    def close(self) -> None: ...


class Stage5OpenLoopValidator:
    """固定观测调用 WAM，只保存计划和 ghost，不产生任何环境控制。"""

    def __init__(self, client: WamClient, output_dir: Path):
        self.client = client
        self.output_dir = output_dir

    @staticmethod
    def _plan_statistics(plan: WamPlan) -> dict[str, Any]:
        yaw_norm = np.linalg.norm(plan.base_plan[:, 2:4], axis=-1)
        rotations = rotation6d_rows_to_matrix(plan.manipulator_plan[:, 3:9])
        orthogonal_error = np.max(
            np.abs(rotations @ np.swapaxes(rotations, -1, -2) - np.eye(3)), axis=(-2, -1)
        )
        determinant = np.linalg.det(rotations)
        return {
            "base_xy_min": plan.base_plan[:, :2].min(axis=0),
            "base_xy_max": plan.base_plan[:, :2].max(axis=0),
            "yaw_unit_norm_min": float(yaw_norm.min()),
            "yaw_unit_norm_max": float(yaw_norm.max()),
            "eef_xyz_min": plan.manipulator_plan[:, :3].min(axis=0),
            "eef_xyz_max": plan.manipulator_plan[:, :3].max(axis=0),
            "rotation_orthogonal_error_max": float(orthogonal_error.max()),
            "rotation_det_min": float(determinant.min()),
            "rotation_det_max": float(determinant.max()),
            "hand_min": float(plan.manipulator_plan[:, 9].min()),
            "hand_max": float(plan.manipulator_plan[:, 9].max()),
            "finite": bool(
                np.isfinite(plan.base_plan).all()
                and np.isfinite(plan.manipulator_plan).all()
            ),
        }

    def _write_ghost_svg(
        self,
        base_world: np.ndarray,
        eef_world: np.ndarray,
        path: Path,
    ) -> None:
        """无 matplotlib 依赖的 Base/EEF XY ghost replay。"""
        all_xy = np.vstack([base_world[:, :2], eef_world[:, :2]])
        lower = all_xy.min(axis=0) - 0.05
        upper = all_xy.max(axis=0) + 0.05
        span = np.maximum(upper - lower, 1e-3)

        def point(xy: np.ndarray) -> tuple[float, float]:
            normalized = (xy - lower) / span
            return 40.0 + 520.0 * normalized[0], 360.0 - 320.0 * normalized[1]

        base_points = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(point, base_world[:, :2]))
        eef_points = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(point, eef_world[:, :2]))
        circles = []
        for index, xy in enumerate(base_world[:, :2]):
            x, y = point(xy)
            circles.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#1565c0"/><text x="{x+7:.1f}" y="{y-7:.1f}" font-size="12">B{index}</text>')
        for index, xy in enumerate(eef_world[:, :2]):
            x, y = point(xy)
            circles.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#e65100"/><text x="{x+7:.1f}" y="{y+15:.1f}" font-size="12">E{index}</text>')
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400" viewBox="0 0 600 400">'
            '<rect width="600" height="400" fill="white"/>'
            '<text x="20" y="24" font-size="16">WAM ghost replay (world XY; no control executed)</text>'
            f'<polyline points="{base_points}" fill="none" stroke="#1565c0" stroke-width="3"/>'
            f'<polyline points="{eef_points}" fill="none" stroke="#e65100" stroke-width="3"/>'
            + "".join(circles)
            + "</svg>"
        )
        path.write_text(svg, encoding="utf-8")

    def run(self, request: PlanRequest) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        grid = request.camera.make_grid(request.head_rgb, request.wrist_rgb)
        started = time.perf_counter()
        plan = self.client.infer(request)
        wall_latency = time.perf_counter() - started
        if plan.request_id != request.request_id or plan.episode_id != request.episode_id:
            raise ValueError("WAM 计划元数据与固定请求不一致")
        base_world, eef_world, eef_rotation_world = plan_targets_world(
            request.anchor_base_pose,
            plan.base_plan,
            plan.manipulator_plan,
            request.anchor_base_height,
        )
        np.savez_compressed(
            self.output_dir / "stage5_open_loop_plan.npz",
            target_tick_offsets=plan.target_tick_offsets,
            base_plan_physical=plan.base_plan,
            manipulator_plan_physical=plan.manipulator_plan,
            base_world=base_world,
            eef_world=eef_world,
            eef_rotation_world=eef_rotation_world,
        )
        self._write_ghost_svg(base_world, eef_world, self.output_dir / "stage5_ghost_replay.svg")
        stats = self._plan_statistics(plan)
        dynamics = evaluate_plan_dynamics(
            plan.target_tick_offsets,
            plan.base_plan,
            plan.manipulator_plan,
            request.state_condition,
        )
        quality = SafetyConfig()
        passed = bool(
            stats["finite"]
            and abs(stats["yaw_unit_norm_min"] - 1.0) < 5e-3
            and abs(stats["yaw_unit_norm_max"] - 1.0) < 5e-3
            and stats["rotation_orthogonal_error_max"] < 1e-5
            and abs(stats["rotation_det_min"] - 1.0) < 1e-5
            and abs(stats["rotation_det_max"] - 1.0) < 1e-5
            and np.all(plan.base_yaw_vector_norm >= quality.min_base_yaw_vector_norm)
            and np.all(plan.base_yaw_vector_norm <= quality.max_base_yaw_vector_norm)
            and np.all(
                plan.eef_rotation6d_row_norm >= quality.min_eef_rotation6d_row_norm
            )
            and np.all(
                plan.eef_rotation6d_row_norm <= quality.max_eef_rotation6d_row_norm
            )
            and np.all(
                plan.eef_rotation6d_abs_cos <= quality.max_eef_rotation6d_abs_cos
            )
            and (
                plan.io_diagnostics is None
                or bool(plan.io_diagnostics.get("output_contract_pass", True))
            )
            and bool(dynamics["temporal_contract_pass"])
        )
        report = {
            "stage": 5,
            "status": "passed" if passed else "failed",
            "closed_loop_execution": False,
            "ghost_only": True,
            "request": {
                "request_id": request.request_id,
                "episode_id": request.episode_id,
                "anchor_tick": request.anchor_tick,
                "instruction": request.instruction,
                "state_condition_shape": request.state_condition.shape,
                "state_condition_dtype": str(request.state_condition.dtype),
                "state_condition_finite": bool(np.isfinite(request.state_condition).all()),
                "head_clip_shape": request.head_rgb.shape,
                "wrist_clip_shape": request.wrist_rgb.shape,
                "grid_shape": grid.shape,
                "camera_fps": request.camera.control_fps,
                "grid_contract": "head_top_left,wrist_top_right,black_bottom",
                "black_bottom_verified": bool(np.all(grid[:, request.camera.height :, :] == 0)),
            },
            "plan": {
                "output_space": plan.output_space,
                "target_tick_offsets": plan.target_tick_offsets,
                "block_anchor_offsets": plan.block_anchor_offsets,
                "reported_inference_latency_s": plan.inference_latency_s,
                "client_wall_latency_s": wall_latency,
                "statistics": stats,
                "geometry_before_projection": {
                    "base_yaw_vector_norm": plan.base_yaw_vector_norm,
                    "eef_rotation6d_row_norm": plan.eef_rotation6d_row_norm,
                    "eef_rotation6d_abs_cos": plan.eef_rotation6d_abs_cos,
                },
                "io_diagnostics": plan.io_diagnostics,
                "training_dynamics": dynamics,
            },
        }
        write_json(self.output_dir / "stage5_report.json", report)
        return report


class ActivePlanExecutor:
    """将计划固定到提交时 anchor，并只执行配置的 receding horizon。"""

    def __init__(self, safety: SafetyConfig):
        self.safety = safety
        self.plan: WamPlan | None = None
        self.absolute_ticks: np.ndarray | None = None
        self.base_world: np.ndarray | None = None
        self.eef_world: np.ndarray | None = None
        self.eef_rotation_world: np.ndarray | None = None
        self.hand_targets: np.ndarray | None = None
        self.dense_ticks: np.ndarray | None = None
        self.base_trajectory: np.ndarray | None = None
        self.eef_trajectory: np.ndarray | None = None
        self.hand_trajectory: np.ndarray | None = None
        self.last_raw_target: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
        self.last_trajectory_target: tuple[
            np.ndarray, np.ndarray, np.ndarray, float
        ] | None = None
        self.last_feedforward: dict[str, np.ndarray | float] | None = None
        self.commit_end_tick = -1
        self.rejected: list[str] = []

    def accept(self, plan: WamPlan, request: PlanRequest, current: RobotState) -> bool:
        if plan.episode_id != request.episode_id:
            self.rejected.append("episode_mismatch")
            return False
        if not self.safety.unrestricted and plan.io_diagnostics is not None and not bool(
            plan.io_diagnostics.get("output_contract_pass", True)
        ):
            server_dynamics = plan.io_diagnostics.get("training_dynamics", {})
            if not bool(server_dynamics.get("temporal_contract_pass", True)):
                self.rejected.append("server_output_outside_training_dynamics")
            elif not bool(plan.io_diagnostics.get("global_minmax_pass", True)):
                self.rejected.append("server_output_outside_training_minmax")
            else:
                self.rejected.append("server_output_contract_failed")
            return False
        if not self.safety.unrestricted and (
            np.any(plan.base_yaw_vector_norm < self.safety.min_base_yaw_vector_norm) or np.any(
            plan.base_yaw_vector_norm > self.safety.max_base_yaw_vector_norm
            )
        ):
            self.rejected.append("base_yaw_vector_norm")
            return False
        if not self.safety.unrestricted and (
            np.any(
                plan.eef_rotation6d_row_norm < self.safety.min_eef_rotation6d_row_norm
            )
            or np.any(
                plan.eef_rotation6d_row_norm > self.safety.max_eef_rotation6d_row_norm
            )
        ):
            self.rejected.append("eef_rotation6d_row_norm")
            return False
        if not self.safety.unrestricted and np.any(
            plan.eef_rotation6d_abs_cos > self.safety.max_eef_rotation6d_abs_cos
        ):
            self.rejected.append("eef_rotation6d_nonorthogonal")
            return False
        if not self.safety.unrestricted:
            dynamics = evaluate_plan_dynamics(
                plan.target_tick_offsets,
                plan.base_plan,
                plan.manipulator_plan,
                request.state_condition,
            )
            if not bool(dynamics["temporal_contract_pass"]):
                self.rejected.append("output_outside_training_dynamics")
                return False
        absolute_ticks = plan.anchor_tick + plan.target_tick_offsets
        keep = absolute_ticks > current.tick
        if not np.any(keep):
            self.rejected.append("fully_stale")
            return False
        base_world, eef_world, rotations = plan_targets_world(
            request.anchor_base_pose,
            plan.base_plan,
            plan.manipulator_plan,
            request.anchor_base_height,
        )
        self.plan = plan
        # 计划只预测未来 offsets；把提交时的实测状态
        # 作为 offset=0 锚点加入插值，避免计划刚提交就阶跃到第一个未来点。
        self.absolute_ticks = np.concatenate(
            [np.asarray([current.tick], dtype=absolute_ticks.dtype), absolute_ticks[keep]]
        )
        self.base_world = np.concatenate(
            [np.asarray(current.base_pose, dtype=np.float64)[None], base_world[keep]], axis=0
        )
        self.eef_world = np.concatenate(
            [np.asarray(current.eef_position, dtype=np.float64)[None], eef_world[keep]], axis=0
        )
        self.eef_rotation_world = np.concatenate(
            [np.asarray(current.eef_rotation, dtype=np.float64)[None], rotations[keep]], axis=0
        )
        self.hand_targets = np.concatenate(
            [
                np.asarray([current.hand_position], dtype=np.float64),
                plan.manipulator_plan[keep, 9].astype(np.float64, copy=True),
            ]
        )
        self.commit_end_tick = current.tick + self.safety.execute_ticks
        self.dense_ticks = np.arange(
            current.tick, self.commit_end_tick + 1, dtype=np.int64
        )
        # Base yaw 必须先围绕实测 anchor 展开，再做三次轨迹拟合，否则跨过
        # +/-pi 时会插值走长弧。PCHIP 严格经过所有结点且抑制过冲。
        yaw = np.empty(len(self.base_world), dtype=np.float64)
        yaw[0] = self.base_world[0, 2]
        for index in range(1, len(yaw)):
            yaw[index] = yaw[index - 1] + float(
                wrap_angle(self.base_world[index, 2] - self.base_world[index - 1, 2])
            )
        base_knots = np.column_stack([self.base_world[:, :2], yaw])
        self.base_trajectory = _pchip_path(
            self.absolute_ticks, base_knots, self.dense_ticks
        )
        self.base_trajectory[:, 2] = np.asarray(
            [wrap_angle(value) for value in self.base_trajectory[:, 2]]
        )
        self.eef_trajectory = _pchip_path(
            self.absolute_ticks, self.eef_world, self.dense_ticks
        )
        self.hand_trajectory = _pchip_path(
            self.absolute_ticks, self.hand_targets, self.dense_ticks
        )
        return True

    def _sample_raw(
        self, tick: int, *, smooth_rotation: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        assert self.absolute_ticks is not None
        assert self.base_world is not None
        assert self.eef_world is not None
        assert self.eef_rotation_world is not None
        assert self.hand_targets is not None
        if tick <= self.absolute_ticks[0] or len(self.absolute_ticks) == 1:
            index = 0
            fraction = 0.0
        else:
            right = int(np.searchsorted(self.absolute_ticks, tick, side="right"))
            right = min(right, len(self.absolute_ticks) - 1)
            left = max(0, right - 1)
            denominator = max(1, int(self.absolute_ticks[right] - self.absolute_ticks[left]))
            fraction = float(np.clip((tick - self.absolute_ticks[left]) / denominator, 0.0, 1.0))
            index = left
            if right != left:
                base = (1.0 - fraction) * self.base_world[left] + fraction * self.base_world[right]
                base[2] = self.base_world[left, 2] + fraction * float(
                    wrap_angle(self.base_world[right, 2] - self.base_world[left, 2])
                )
                eef = (1.0 - fraction) * self.eef_world[left] + fraction * self.eef_world[right]
                rotation_fraction = (
                    fraction * fraction * (3.0 - 2.0 * fraction)
                    if smooth_rotation
                    else fraction
                )
                rotation = interpolate_rotation(
                    self.eef_rotation_world[left],
                    self.eef_rotation_world[right],
                    rotation_fraction,
                )
                hand = float(
                    (1.0 - fraction) * self.hand_targets[left]
                    + fraction * self.hand_targets[right]
                )
                return base, eef, rotation, hand
        return (
            self.base_world[index].copy(),
            self.eef_world[index].copy(),
            self.eef_rotation_world[index].copy(),
            float(self.hand_targets[index]),
        )

    def _sample_trajectory(
        self, tick: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        assert self.dense_ticks is not None
        assert self.base_trajectory is not None
        assert self.eef_trajectory is not None
        assert self.hand_trajectory is not None
        index = int(np.clip(tick - self.dense_ticks[0], 0, len(self.dense_ticks) - 1))
        _, _, rotation, _ = self._sample_raw(tick, smooth_rotation=True)
        return (
            self.base_trajectory[index].copy(),
            self.eef_trajectory[index].copy(),
            rotation,
            float(self.hand_trajectory[index]),
        )

    def sample(self, current: RobotState) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, float] | None, str]:
        if self.plan is None:
            return None, "no_plan"
        age = current.sim_time - self.plan.anchor_sim_time
        if not self.safety.unrestricted and age > self.safety.plan_timeout_s:
            return None, "plan_timeout"
        # 当前 command 会在一次 physics/control step 后生效，因此应采样下一
        # 个 tick。执行 16 次时依次命中 t+1...t+16，而不是 t...t+15。
        command_tick = current.tick + 1
        if command_tick > self.commit_end_tick:
            return None, "commit_exhausted"
        raw_target = self._sample_raw(command_tick)
        trajectory_target = (
            self._sample_trajectory(command_tick)
            if self.safety.controller_mode == "smooth"
            else raw_target
        )
        previous_target = (
            self._sample_trajectory(command_tick - 1)
            if self.safety.controller_mode == "smooth"
            else self._sample_raw(command_tick - 1)
        )
        dt = 1.0 / self.safety.control_fps
        yaw_rate = float(
            wrap_angle(trajectory_target[0][2] - previous_target[0][2]) / dt
        )
        self.last_raw_target = raw_target
        self.last_trajectory_target = trajectory_target
        self.last_feedforward = {
            "base_linear_velocity_world": (
                trajectory_target[0][:2] - previous_target[0][:2]
            )
            / dt,
            "base_yaw_velocity": yaw_rate,
            "eef_linear_velocity_world": (
                trajectory_target[1] - previous_target[1]
            )
            / dt,
            "eef_angular_velocity_world": _rotation_vector_between(
                trajectory_target[2], previous_target[2]
            )
            / dt,
        }
        return trajectory_target, "tracking"


class SafetySupervisor:
    def __init__(self, config: SafetyConfig):
        self.config = config
        self.previous_base_forward = 0.0
        self.previous_base_yaw = 0.0
        self.previous_eef_linear = np.zeros(3, dtype=np.float64)
        self.previous_eef_angular = np.zeros(3, dtype=np.float64)

    def _reset_motion_history(self) -> None:
        self.previous_base_forward = 0.0
        self.previous_base_yaw = 0.0
        self.previous_eef_linear.fill(0.0)
        self.previous_eef_angular.fill(0.0)

    def stop(self, state: RobotState, reason: str) -> ControlCommand:
        self._reset_motion_history()
        lower, upper = self._joint_bounds(state)
        return ControlCommand(
            base_forward_velocity=0.0,
            base_yaw_velocity=0.0,
            eef_position_target=state.eef_position.copy(),
            eef_rotation_target=state.eef_rotation.copy(),
            hand_target=state.hand_position,
            joint_lower=lower,
            joint_upper=upper,
            emergency_stop=True,
            reason=reason,
        )

    def _joint_bounds(self, state: RobotState) -> tuple[np.ndarray, np.ndarray]:
        if self.config.unrestricted:
            # 仅绕过本层和 Isaac 适配器的软件 clamp；USD/PhysX 硬限位仍生效。
            return np.full_like(state.joint_lower, -1e6), np.full_like(
                state.joint_upper, 1e6
            )
        width = state.joint_upper - state.joint_lower
        margin = np.minimum(self.config.joint_limit_margin, 0.25 * width)
        return state.joint_lower + margin, state.joint_upper - margin

    def compute(
        self,
        state: RobotState,
        targets: tuple[np.ndarray, np.ndarray, np.ndarray, float],
        feedforward: dict[str, np.ndarray | float] | None = None,
    ) -> tuple[ControlCommand, dict[str, Any]]:
        base_target, eef_target, rotation_target, hand_target = targets
        lower, upper = self._joint_bounds(state)
        dt = 1.0 / self.config.control_fps
        heading = np.asarray([np.cos(state.base_pose[2]), np.sin(state.base_pose[2])])
        left = np.asarray([-heading[1], heading[0]])
        base_error = np.asarray(base_target[:2]) - state.base_pose[:2]
        longitudinal_error = float(np.dot(base_error, heading))
        lateral_error = float(np.dot(base_error, left))
        feedforward = feedforward or {}
        base_velocity_world = np.asarray(
            feedforward.get("base_linear_velocity_world", np.zeros(2)),
            dtype=np.float64,
        )
        base_forward_feedforward = float(np.dot(base_velocity_world, heading))
        base_yaw_feedforward = float(feedforward.get("base_yaw_velocity", 0.0))
        if self.config.controller_mode == "smooth":
            forward = (
                base_forward_feedforward
                + self.config.base_position_gain_s_inv * longitudinal_error
            )
            yaw_tracking_velocity = (
                base_yaw_feedforward
                + self.config.base_yaw_gain_s_inv
                * float(wrap_angle(base_target[2] - state.base_pose[2]))
            )
        else:
            # raw 仅用于复现旧控制：要求一个 control tick 内消除全部 pose error。
            forward = longitudinal_error / dt
            yaw_tracking_velocity = float(
                wrap_angle(base_target[2] - state.base_pose[2]) / dt
            )
        # 前进时朝横向目标转向；倒车时相同的 steering 会产生相反横移，因此
        # 修正符号也要反向。纵向误差接近零时默认按前进方向开始转向。
        travel_direction = -1.0 if longitudinal_error < -1e-6 else 1.0
        lateral_yaw_correction = float(
            np.clip(
                travel_direction
                * self.config.base_lateral_gain_rps_per_m
                * lateral_error,
                -self.config.max_base_lateral_correction_rps,
                self.config.max_base_lateral_correction_rps,
            )
        )
        yaw_velocity = yaw_tracking_velocity + lateral_yaw_correction
        base_diagnostics = {
            "base_longitudinal_error_m": longitudinal_error,
            "base_lateral_error_m": lateral_error,
            "base_forward_feedforward_mps": base_forward_feedforward,
            "base_yaw_feedforward_rps": base_yaw_feedforward,
            "base_forward_unfiltered_mps": forward,
            "base_yaw_unfiltered_rps": yaw_velocity,
            "base_yaw_tracking_velocity_rps": yaw_tracking_velocity,
            "base_lateral_yaw_correction_rps": lateral_yaw_correction,
        }
        if self.config.unrestricted and self.config.controller_mode == "raw":
            return ControlCommand(
                base_forward_velocity=forward,
                base_yaw_velocity=yaw_velocity,
                eef_position_target=np.asarray(eef_target, dtype=np.float64).copy(),
                eef_rotation_target=np.asarray(rotation_target, dtype=np.float64).copy(),
                hand_target=float(hand_target),
                joint_lower=lower,
                joint_upper=upper,
                emergency_stop=False,
                reason="tracking_unrestricted",
            ), {
                "workspace_clamped": False,
                "base_linear_clamped": False,
                "base_yaw_clamped": False,
                "eef_linear_clamped": False,
                "eef_angular_clamped": False,
                "joint_limit_stop": False,
                "unrestricted": True,
                **base_diagnostics,
            }
        # PhysX 回读关节位置时会产生微小浮点误差；只有真正越过 limit 才停车。
        tolerance = 1e-5
        if not self.config.unrestricted and (
            np.any(state.joint_position < state.joint_lower - tolerance)
            or np.any(state.joint_position > state.joint_upper + tolerance)
        ):
            return self.stop(state, "joint_limit_violation"), {"joint_limit_stop": True}

        speed_limited_forward = float(
            np.clip(forward, -self.config.max_base_linear_mps, self.config.max_base_linear_mps)
        )
        speed_limited_yaw = float(
            np.clip(yaw_velocity, -self.config.max_base_yaw_rps, self.config.max_base_yaw_rps)
        )
        clipped_forward = float(
            np.clip(
                speed_limited_forward,
                self.previous_base_forward
                - self.config.max_base_linear_accel_mps2 * dt,
                self.previous_base_forward
                + self.config.max_base_linear_accel_mps2 * dt,
            )
        )
        clipped_yaw = float(
            np.clip(
                speed_limited_yaw,
                self.previous_base_yaw - self.config.max_base_yaw_accel_rps2 * dt,
                self.previous_base_yaw + self.config.max_base_yaw_accel_rps2 * dt,
            )
        )

        base_rotation = yaw_matrix(state.base_pose[2])
        base_origin = np.asarray(
            [state.base_pose[0], state.base_pose[1], state.base_height]
        )
        eef_target_base = (np.asarray(eef_target) - base_origin) @ base_rotation
        workspace_target_base = (
            eef_target_base
            if self.config.unrestricted
            else np.clip(
                eef_target_base,
                np.asarray(self.config.workspace_base_lower),
                np.asarray(self.config.workspace_base_upper),
            )
        )
        workspace_target = workspace_target_base @ base_rotation.T + base_origin
        eef_linear_feedforward = np.asarray(
            feedforward.get("eef_linear_velocity_world", np.zeros(3)),
            dtype=np.float64,
        )
        eef_linear_unfiltered = (
            eef_linear_feedforward
            + self.config.eef_position_gain_s_inv
            * (workspace_target - state.eef_position)
        )
        speed_limited_eef_linear, eef_linear_speed_clipped = limit_norm(
            eef_linear_unfiltered, self.config.max_eef_linear_mps
        )
        linear_delta, eef_linear_accel_clipped = limit_norm(
            speed_limited_eef_linear - self.previous_eef_linear,
            self.config.max_eef_linear_accel_mps2 * dt,
        )
        eef_linear_command = self.previous_eef_linear + linear_delta
        safe_eef_target = state.eef_position + eef_linear_command * dt

        angular_error = _rotation_vector_between(rotation_target, state.eef_rotation)
        eef_angular_feedforward = np.asarray(
            feedforward.get("eef_angular_velocity_world", np.zeros(3)),
            dtype=np.float64,
        )
        eef_angular_unfiltered = (
            eef_angular_feedforward
            + self.config.eef_rotation_gain_s_inv * angular_error
        )
        speed_limited_eef_angular, eef_angular_speed_clipped = limit_norm(
            eef_angular_unfiltered, self.config.max_eef_angular_rps
        )
        angular_delta, eef_angular_accel_clipped = limit_norm(
            speed_limited_eef_angular - self.previous_eef_angular,
            self.config.max_eef_angular_accel_rps2 * dt,
        )
        eef_angular_command = self.previous_eef_angular + angular_delta
        safe_rotation = _apply_rotation_vector(
            state.eef_rotation, eef_angular_command * dt
        )
        self.previous_base_forward = clipped_forward
        self.previous_base_yaw = clipped_yaw
        self.previous_eef_linear = eef_linear_command
        self.previous_eef_angular = eef_angular_command
        command = ControlCommand(
            base_forward_velocity=clipped_forward,
            base_yaw_velocity=clipped_yaw,
            eef_position_target=safe_eef_target,
            eef_rotation_target=safe_rotation,
            hand_target=float(
                hand_target
                if self.config.unrestricted
                else np.clip(hand_target, state.hand_lower, state.hand_upper)
            ),
            joint_lower=lower,
            joint_upper=upper,
            emergency_stop=False,
            reason=(
                "tracking_smoothed_unrestricted"
                if self.config.unrestricted
                else "tracking_smoothed"
            ),
        )
        flags = {
            "workspace_clamped": bool(np.any(workspace_target_base != eef_target_base)),
            "base_linear_clamped": clipped_forward != forward,
            "base_yaw_clamped": clipped_yaw != yaw_velocity,
            "base_linear_speed_clamped": speed_limited_forward != forward,
            "base_yaw_speed_clamped": speed_limited_yaw != yaw_velocity,
            "base_linear_accel_clamped": clipped_forward != speed_limited_forward,
            "base_yaw_accel_clamped": clipped_yaw != speed_limited_yaw,
            "eef_linear_clamped": bool(
                eef_linear_speed_clipped or eef_linear_accel_clipped
            ),
            "eef_angular_clamped": bool(
                eef_angular_speed_clipped or eef_angular_accel_clipped
            ),
            "eef_linear_speed_clamped": eef_linear_speed_clipped,
            "eef_linear_accel_clamped": eef_linear_accel_clipped,
            "eef_angular_speed_clamped": eef_angular_speed_clipped,
            "eef_angular_accel_clamped": eef_angular_accel_clipped,
            "eef_linear_feedforward_world_mps": eef_linear_feedforward,
            "eef_linear_unfiltered_world_mps": eef_linear_unfiltered,
            "eef_linear_command_world_mps": eef_linear_command,
            "eef_angular_feedforward_world_rps": eef_angular_feedforward,
            "eef_angular_unfiltered_world_rps": eef_angular_unfiltered,
            "eef_angular_command_world_rps": eef_angular_command,
            "joint_limit_stop": False,
            "unrestricted": self.config.unrestricted,
            "controller_mode": self.config.controller_mode,
            **base_diagnostics,
        }
        return command, flags


class EpisodeLogger:
    """所有 episode 都落盘；失败、超时和异常不会触发删除。"""

    def __init__(self, root: Path, episode_id: int):
        self.path = root / f"episode_{episode_id:06d}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict[str, Any]] = []

    def record(self, row: dict[str, Any]) -> None:
        self.rows.append(_json_value(row))

    def finish(self, summary: dict[str, Any]) -> None:
        with (self.path / "ticks.jsonl").open("w", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        summary = dict(summary)
        summary["preserved"] = True
        summary["log_directory"] = str(self.path)
        write_json(self.path / "summary.json", summary)


class SafeClosedLoopRunner:
    """30 Hz 控制循环；推理异步、旧计划继续执行、超时立即停车。"""

    def __init__(
        self,
        env: G1Environment,
        planner: AsyncLatestOnlyPlanner,
        safety: SafetyConfig,
        output_dir: Path,
        camera: CameraContract | None = None,
        replan_interval_ticks: int = 4,
        realtime_pacing: bool = True,
    ):
        if replan_interval_ticks < 1:
            raise ValueError("replan_interval_ticks 必须 >= 1")
        self.env = env
        self.planner = planner
        self.safety = safety
        self.output_dir = output_dir
        self.camera = camera or CameraContract(control_fps=safety.control_fps)
        self.replan_interval_ticks = replan_interval_ticks
        self.realtime_pacing = bool(realtime_pacing)

    def _request(
        self,
        request_id: int,
        episode_id: int,
        instruction: str,
        state: RobotState,
    ) -> PlanRequest:
        head, wrist = self.env.get_rgb()
        return PlanRequest(
            request_id=request_id,
            episode_id=episode_id,
            anchor_tick=state.tick,
            anchor_sim_time=state.sim_time,
            instruction=instruction,
            head_rgb=head,
            wrist_rgb=wrist,
            state_condition=self.env.state_condition(),
            anchor_base_pose=state.base_pose,
            anchor_eef_position=state.eef_position,
            anchor_eef_rotation=state.eef_rotation,
            anchor_base_height=state.base_height,
            camera=self.camera,
        )

    def run_episode(self, episode_id: int, task: TaskSpec, max_ticks: int) -> dict[str, Any]:
        state = self.env.reset(task)
        self.planner.reset(episode_id)
        executor = ActivePlanExecutor(self.safety)
        supervisor = SafetySupervisor(self.safety)
        logger = EpisodeLogger(self.output_dir, episode_id)
        requests: dict[int, PlanRequest] = {}
        request_id = episode_id * 1_000_000
        submitted_at_start = self.planner.submitted
        replaced_at_start = self.planner.replaced_pending
        success = False
        termination_reason = "max_ticks"
        inference_latencies: list[float] = []
        timeout_stops = 0
        clamp_counts: dict[str, int] = {}
        environment_event_counts = {
            "collision": 0,
            "ik_failure": 0,
            "joint_limit_clamped": 0,
        }
        base_path = 0.0
        eef_path = 0.0
        base_tracking_errors: list[float] = []
        base_yaw_tracking_errors: list[float] = []
        eef_tracking_errors: list[float] = []
        eef_rotation_tracking_errors: list[float] = []
        base_linear_commands: list[float] = []
        base_yaw_commands: list[float] = []
        eef_command_steps: list[float] = []
        control_step_wall_times: list[float] = []
        episode_wall_start = time.perf_counter()

        for local_tick in range(max_ticks):
            if local_tick % self.replan_interval_ticks == 0:
                request_id += 1
                request = self._request(request_id, episode_id, task.instruction, state)
                requests[request_id] = request
                self.planner.submit_latest(request)

            arrived = self.planner.poll()
            accepted_request_id = None
            if arrived is not None:
                inference_latencies.append(arrived.inference_latency_s)
                if arrived.episode_id != episode_id:
                    executor.rejected.append("old_episode")
                else:
                    source_request = requests.get(arrived.request_id)
                    if source_request is None:
                        executor.rejected.append("unknown_request")
                    elif executor.accept(arrived, source_request, state):
                        accepted_request_id = arrived.request_id

            targets, mode = executor.sample(state)
            if targets is None:
                command = supervisor.stop(state, mode)
                flags = {"timeout_stop": mode == "plan_timeout"}
                timeout_stops += int(mode == "plan_timeout")
            else:
                command, flags = supervisor.compute(state, targets)
                base_target, eef_target, rotation_target, _ = targets
                base_tracking_errors.append(
                    float(np.linalg.norm(base_target[:2] - state.base_pose[:2]))
                )
                base_yaw_tracking_errors.append(
                    abs(float(wrap_angle(base_target[2] - state.base_pose[2])))
                )
                eef_tracking_errors.append(
                    float(np.linalg.norm(eef_target - state.eef_position))
                )
                relative_rotation = rotation_target @ state.eef_rotation.T
                rotation_cosine = float(
                    np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0)
                )
                eef_rotation_tracking_errors.append(float(np.arccos(rotation_cosine)))
            for name, active in flags.items():
                clamp_counts[name] = clamp_counts.get(name, 0) + int(active)

            base_linear_commands.append(abs(command.base_forward_velocity))
            base_yaw_commands.append(abs(command.base_yaw_velocity))
            eef_command_steps.append(
                float(np.linalg.norm(command.eef_position_target - state.eef_position))
            )
            control_started = time.perf_counter()
            next_state, info = self.env.step(command)
            control_step_wall_times.append(time.perf_counter() - control_started)
            for event_name in environment_event_counts:
                environment_event_counts[event_name] += int(bool(info.get(event_name, False)))
            base_path += float(np.linalg.norm(next_state.base_pose[:2] - state.base_pose[:2]))
            eef_path += float(np.linalg.norm(next_state.eef_position - state.eef_position))
            logger.record(
                {
                    "tick": state.tick,
                    "sim_time": state.sim_time,
                    "active_plan_id": executor.plan.request_id if executor.plan else None,
                    "accepted_request_id": accepted_request_id,
                    "plan_mode": mode,
                    "base_pose": state.base_pose,
                    "eef_position": state.eef_position,
                    "joint_position": state.joint_position,
                    "command": asdict(command),
                    "safety_flags": flags,
                    "info": info,
                }
            )
            state = next_state
            success = bool(info.get("task_success", False))
            if success:
                termination_reason = "task_success"
                break
            if bool(info.get("terminated", False) or info.get("truncated", False)):
                termination_reason = str(info.get("termination_reason", "environment_done"))
                break
            if self.realtime_pacing:
                deadline = episode_wall_start + (local_tick + 1) / self.safety.control_fps
                time.sleep(max(0.0, deadline - time.perf_counter()))
            else:
                # 让零延迟 mock future 获得调度机会；真实仿真 step 本身已远长于此。
                time.sleep(0)

        summary = {
            "stage": 6,
            "episode_id": episode_id,
            "seed": task.seed,
            "success": success,
            "termination_reason": termination_reason,
            "ticks": len(logger.rows),
            "base_path_length_m": base_path,
            "eef_path_length_m": eef_path,
            "inference_latency_mean_s": (
                float(np.mean(inference_latencies)) if inference_latencies else None
            ),
            "inference_latency_p50_s": percentile(inference_latencies, 0.50),
            "inference_latency_p95_s": percentile(inference_latencies, 0.95),
            "control_step_wall_p50_s": percentile(control_step_wall_times, 0.50),
            "control_step_wall_p95_s": percentile(control_step_wall_times, 0.95),
            "base_tracking_rmse_m": root_mean_square(base_tracking_errors),
            "base_yaw_tracking_rmse_rad": root_mean_square(base_yaw_tracking_errors),
            "eef_tracking_rmse_m": root_mean_square(eef_tracking_errors),
            "eef_rotation_tracking_rmse_rad": root_mean_square(
                eef_rotation_tracking_errors
            ),
            "base_linear_command_abs_mean_mps": float(np.mean(base_linear_commands)),
            "base_linear_command_abs_max_mps": float(np.max(base_linear_commands)),
            "base_yaw_command_abs_mean_rps": float(np.mean(base_yaw_commands)),
            "base_yaw_command_abs_max_rps": float(np.max(base_yaw_commands)),
            "eef_command_step_mean_m": float(np.mean(eef_command_steps)),
            "eef_command_step_max_m": float(np.max(eef_command_steps)),
            "timeout_stop_count": timeout_stops,
            "environment_event_counts": environment_event_counts,
            "plan_reject_reasons": executor.rejected,
            "safety_trigger_counts": clamp_counts,
            "planner_submitted": self.planner.submitted - submitted_at_start,
            "planner_replaced_pending": self.planner.replaced_pending - replaced_at_start,
            "failure_data_policy": "always_preserve",
        }
        logger.finish(summary)
        return summary


class RandomTaskSampler:
    """固定 seed -> 固定场景、物体、初始 Base 和目标。"""

    def __init__(self, scene_count: int = 10, object_count: int = 20):
        self.scene_count = scene_count
        self.object_count = object_count

    def sample(self, seed: int) -> TaskSpec:
        rng = np.random.default_rng(int(seed))
        object_pose = np.asarray(
            [rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(0.70, 0.95), rng.uniform(-np.pi, np.pi)]
        )
        base_pose = np.asarray(
            [rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), rng.uniform(-0.25, 0.25)]
        )
        goal_pose = np.asarray(
            [rng.uniform(-0.30, 0.30), rng.uniform(-0.30, 0.30), rng.uniform(0.70, 1.05), rng.uniform(-np.pi, np.pi)]
        )
        object_index = int(rng.integers(0, self.object_count))
        return TaskSpec(
            seed=int(seed),
            scene_index=int(rng.integers(0, self.scene_count)),
            object_index=object_index,
            object_pose=object_pose,
            initial_base_pose=base_pose,
            goal_pose=goal_pose,
            instruction=f"move object {object_index} to the sampled goal",
        )


class MockWamClient:
    """无权重时用于静态/dry-run 的物理计划生成器，不代表模型质量。"""

    def __init__(self, offsets: tuple[int, ...] = (1, 4, 8, 12, 16, 24), latency_s: float = 0.0):
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.latency_s = float(latency_s)

    def infer(self, request: PlanRequest) -> WamPlan:
        if self.latency_s > 0:
            time.sleep(self.latency_s)
        count = len(self.offsets)
        # 按真实 tick offset 构造低速轨迹，避免更改 waypoint 数量时改变速度。
        progress = self.offsets.astype(np.float64) / 24.0
        base = np.zeros((count, 4), dtype=np.float64)
        base[:, 0] = 0.06 * progress
        yaw = 0.04 * progress
        base[:, 2] = np.sin(yaw)
        base[:, 3] = np.cos(yaw)
        anchor_rotation = yaw_matrix(request.anchor_base_pose[2])
        anchor_origin = np.asarray(
            [request.anchor_base_pose[0], request.anchor_base_pose[1], request.anchor_base_height]
        )
        eef_anchor = (request.anchor_eef_position - anchor_origin) @ anchor_rotation
        eef_rotation_anchor = anchor_rotation.T @ request.anchor_eef_rotation
        manipulator = np.zeros((count, 21), dtype=np.float64)
        manipulator[:, :3] = eef_anchor + progress[:, None] * np.asarray([0.02, 0.0, 0.015])
        for index, fraction in enumerate(progress):
            rotation = yaw_matrix(0.03 * fraction) @ eef_rotation_anchor
            manipulator[index, 3:9] = matrix_to_rotation6d_rows(rotation)
        manipulator[:, 9] = 0.5
        return WamPlan(
            request_id=request.request_id,
            episode_id=request.episode_id,
            anchor_tick=request.anchor_tick,
            anchor_sim_time=request.anchor_sim_time,
            arrival_sim_time=request.anchor_sim_time + self.latency_s,
            target_tick_offsets=self.offsets,
            base_plan=base,
            manipulator_plan=manipulator,
            output_space="physical",
            inference_latency_s=self.latency_s,
        )

    def reset(self, episode_id: int) -> None:
        del episode_id


class MockG1Environment:
    """只用于验证时序/安全/日志，不替代 Isaac 动力学测试。"""

    def __init__(self, camera: CameraContract | None = None):
        self.camera = camera or CameraContract()
        self.state: RobotState | None = None
        self.goal = np.zeros(3)

    def reset(self, task: TaskSpec) -> RobotState:
        joints = np.zeros(9, dtype=np.float64)
        self.goal = task.goal_pose[:3]
        self.state = RobotState(
            tick=0,
            sim_time=0.0,
            base_pose=task.initial_base_pose.copy(),
            eef_position=np.asarray([task.initial_base_pose[0] + 0.45, task.initial_base_pose[1], 0.9]),
            eef_rotation=np.eye(3),
            joint_position=joints,
            joint_lower=np.full_like(joints, -2.0),
            joint_upper=np.full_like(joints, 2.0),
            hand_position=0.5,
        )
        return self.state

    def get_rgb(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.state is not None
        value = np.uint8(self.state.tick % 255)
        head = np.full((1, self.camera.height, self.camera.width, 3), value, dtype=np.uint8)
        wrist = np.full((1, self.camera.height, self.camera.width, 3), 255 - value, dtype=np.uint8)
        return head, wrist

    def state_condition(self) -> np.ndarray:
        assert self.state is not None
        position_base, rotation_base = pose_world_to_base(
            self.state.base_pose,
            self.state.eef_position,
            self.state.eef_rotation,
            self.state.base_height,
        )
        return np.concatenate([position_base, matrix_to_rpy(rotation_base)]).astype(
            np.float32
        )

    def step(self, command: ControlCommand) -> tuple[RobotState, dict[str, Any]]:
        assert self.state is not None
        dt = 1.0 / self.camera.control_fps
        yaw = self.state.base_pose[2] + command.base_yaw_velocity * dt
        base = self.state.base_pose.copy()
        base[:2] += command.base_forward_velocity * dt * np.asarray([np.cos(yaw), np.sin(yaw)])
        base[2] = float(wrap_angle(yaw))
        next_state = RobotState(
            tick=self.state.tick + 1,
            sim_time=self.state.sim_time + dt,
            base_pose=base,
            eef_position=command.eef_position_target.copy(),
            eef_rotation=command.eef_rotation_target.copy(),
            joint_position=np.clip(self.state.joint_position, command.joint_lower, command.joint_upper),
            joint_lower=self.state.joint_lower,
            joint_upper=self.state.joint_upper,
            base_height=self.state.base_height,
            hand_position=command.hand_target,
            hand_lower=self.state.hand_lower,
            hand_upper=self.state.hand_upper,
        )
        self.state = next_state
        return next_state, {
            "task_success": False,
            "terminated": False,
            "truncated": False,
            "mock_environment": True,
        }

    def close(self) -> None:
        self.state = None


def aggregate_stage7(summaries: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    success = [bool(item["success"]) for item in summaries]
    latencies = [
        float(item["inference_latency_mean_s"])
        for item in summaries
        if item["inference_latency_mean_s"] is not None
    ]
    report = {
        "stage": 7,
        "episode_count": len(summaries),
        "seed_set": [int(item["seed"]) for item in summaries],
        "success_count": int(sum(success)),
        "success_rate": float(np.mean(success)) if success else None,
        "base_path_length_mean_m": float(np.mean([item["base_path_length_m"] for item in summaries])),
        "eef_path_length_mean_m": float(np.mean([item["eef_path_length_m"] for item in summaries])),
        "inference_latency_mean_s": float(np.mean(latencies)) if latencies else None,
        "inference_latency_p95_s": percentile(latencies, 0.95),
        "base_tracking_rmse_mean_m": float(
            np.mean([item["base_tracking_rmse_m"] for item in summaries if item["base_tracking_rmse_m"] is not None])
        ) if any(item["base_tracking_rmse_m"] is not None for item in summaries) else None,
        "eef_tracking_rmse_mean_m": float(
            np.mean([item["eef_tracking_rmse_m"] for item in summaries if item["eef_tracking_rmse_m"] is not None])
        ) if any(item["eef_tracking_rmse_m"] is not None for item in summaries) else None,
        "timeout_stop_total": int(sum(item["timeout_stop_count"] for item in summaries)),
        "environment_event_totals": {
            name: int(sum(item["environment_event_counts"][name] for item in summaries))
            for name in ("collision", "ik_failure", "joint_limit_clamped")
        },
        "episodes": summaries,
        "comparison_contract": "相同 seed_set、任务生成器版本和成功判定器方可横向比较",
    }
    write_json(output_dir / "stage7_summary.json", report)
    return report
