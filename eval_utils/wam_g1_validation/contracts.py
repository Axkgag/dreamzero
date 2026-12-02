"""阶段 5--7 共用的数据契约和严格形状检查。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _array(value: Any, shape: tuple[int | None, ...], name: str) -> np.ndarray:
    result = np.asarray(value)
    if result.ndim != len(shape):
        raise ValueError(f"{name} 应为 {len(shape)} 维，实际为 {result.shape}")
    for actual, expected in zip(result.shape, shape):
        if expected is not None and actual != expected:
            raise ValueError(f"{name} 期望形状 {shape}，实际为 {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} 包含 NaN/Inf")
    return result


@dataclass(frozen=True)
class CameraContract:
    """MobileManiBench 原始采集 RGB 契约；模型 transform 之后再缩放。"""

    width: int = 520
    height: int = 520
    channels: int = 3
    color_order: str = "RGB"
    control_fps: float = 30.0
    head_slot: tuple[int, int] = (0, 0)
    wrist_slot: tuple[int, int] = (0, 1)

    def validate_clip(self, clip: Any, name: str) -> np.ndarray:
        value = np.asarray(clip)
        expected = (None, self.height, self.width, self.channels)
        value = _array(value, expected, name)
        if value.dtype != np.uint8:
            raise ValueError(f"{name} 必须是 uint8 RGB，实际为 {value.dtype}")
        if value.shape[0] < 1:
            raise ValueError(f"{name} 至少需要一帧")
        return value

    def make_grid(self, head_clip: Any, wrist_clip: Any) -> np.ndarray:
        """生成 [T, 2H, 2W, 3] 网格，下排保持全黑。"""
        head = self.validate_clip(head_clip, "head_rgb")
        wrist = self.validate_clip(wrist_clip, "wrist_rgb")
        if head.shape[0] != wrist.shape[0]:
            raise ValueError("Head/Wrist clip 帧数不一致")
        grid = np.zeros(
            (head.shape[0], self.height * 2, self.width * 2, self.channels),
            dtype=np.uint8,
        )
        grid[:, : self.height, : self.width] = head
        grid[:, : self.height, self.width :] = wrist
        return grid


@dataclass(frozen=True)
class RobotState:
    """控制 tick 边界读取的 G1 状态；所有 pose 都是世界系。"""

    tick: int
    sim_time: float
    base_pose: np.ndarray  # [x, y, yaw]
    eef_position: np.ndarray  # [x, y, z]
    eef_rotation: np.ndarray  # [3, 3]
    joint_position: np.ndarray
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    base_height: float = 0.0
    hand_position: float = 0.0
    hand_lower: float = 0.0
    hand_upper: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_pose", _array(self.base_pose, (3,), "base_pose").astype(np.float64))
        object.__setattr__(
            self,
            "eef_position",
            _array(self.eef_position, (3,), "eef_position").astype(np.float64),
        )
        rotation = _array(self.eef_rotation, (3, 3), "eef_rotation").astype(np.float64)
        object.__setattr__(self, "eef_rotation", rotation)
        joints = _array(self.joint_position, (None,), "joint_position").astype(np.float64)
        lower = _array(self.joint_lower, joints.shape, "joint_lower").astype(np.float64)
        upper = _array(self.joint_upper, joints.shape, "joint_upper").astype(np.float64)
        if np.any(lower >= upper):
            raise ValueError("joint_lower 必须逐维小于 joint_upper")
        if not np.isfinite([self.hand_position, self.hand_lower, self.hand_upper]).all():
            raise ValueError("hand 状态/限位必须是有限值")
        if not np.isfinite(self.base_height):
            raise ValueError("base_height 必须是有限值")
        if self.hand_lower >= self.hand_upper:
            raise ValueError("hand_lower 必须小于 hand_upper")
        object.__setattr__(self, "joint_position", joints)
        object.__setattr__(self, "joint_lower", lower)
        object.__setattr__(self, "joint_upper", upper)


@dataclass(frozen=True)
class PlanRequest:
    """提交给 WAM 的不可变真实观测批次和规划锚点。

    ``head_rgb``/``wrist_rgb``、``timestamps`` 和 ``state_history`` 使用同一
    时间轴。第一次请求通常只有当前一帧；之后每次请求携带上一条计划执行
    期间新到达的真实观测。``state_condition`` 始终是规划 anchor 时刻的最后
    一条 EEF-relative-to-Base 状态。
    """

    request_id: int
    episode_id: int
    anchor_tick: int
    anchor_sim_time: float
    instruction: str
    head_rgb: np.ndarray
    wrist_rgb: np.ndarray
    state_condition: np.ndarray
    anchor_base_pose: np.ndarray
    anchor_eef_position: np.ndarray
    anchor_eef_rotation: np.ndarray
    anchor_base_height: float = 0.0
    camera: CameraContract = field(default_factory=CameraContract)
    timestamps: np.ndarray | None = None
    state_history: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.instruction.strip():
            raise ValueError("instruction 不能为空")
        head = self.camera.validate_clip(self.head_rgb, "head_rgb")
        wrist = self.camera.validate_clip(self.wrist_rgb, "wrist_rgb")
        if head.shape[0] != wrist.shape[0]:
            raise ValueError("Head/Wrist clip 帧数不一致")
        object.__setattr__(self, "head_rgb", head)
        object.__setattr__(self, "wrist_rgb", wrist)
        count = int(head.shape[0])
        object.__setattr__(
            self,
            "state_condition",
            _array(self.state_condition, (6,), "state_condition").astype(np.float32),
        )
        if self.state_history is None:
            state_history = np.repeat(
                np.asarray(self.state_condition, dtype=np.float32)[None],
                count,
                axis=0,
            )
        else:
            state_history = _array(
                self.state_history, (count, 6), "state_history"
            ).astype(np.float32)
        if not np.allclose(
            state_history[-1], self.state_condition, atol=1e-6, rtol=0.0
        ):
            raise ValueError("state_history 最后一项必须等于 anchor state_condition")
        object.__setattr__(self, "state_history", state_history)

        if self.timestamps is None:
            # 兼容 mock/固定输入；真实 v2 闭环必须显式传入逐帧仿真时间。
            timestamps = (
                float(self.anchor_sim_time)
                - np.arange(count - 1, -1, -1, dtype=np.float64)
                / float(self.camera.control_fps)
            )
        else:
            timestamps = _array(
                self.timestamps, (count,), "timestamps"
            ).astype(np.float64)
        if count > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("timestamps 必须严格递增")
        if not np.isclose(
            timestamps[-1], float(self.anchor_sim_time), atol=1e-8, rtol=0.0
        ):
            raise ValueError("timestamps 最后一项必须等于 anchor_sim_time")
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(
            self,
            "anchor_base_pose",
            _array(self.anchor_base_pose, (3,), "anchor_base_pose").astype(np.float64),
        )
        object.__setattr__(
            self,
            "anchor_eef_position",
            _array(self.anchor_eef_position, (3,), "anchor_eef_position").astype(np.float64),
        )
        object.__setattr__(
            self,
            "anchor_eef_rotation",
            _array(self.anchor_eef_rotation, (3, 3), "anchor_eef_rotation").astype(np.float64),
        )
        if not np.isfinite(self.anchor_base_height):
            raise ValueError("anchor_base_height 必须是有限值")


@dataclass(frozen=True)
class WamPlan:
    """已经逆归一化、可供 ghost replay 或控制器消费的物理计划。"""

    request_id: int
    episode_id: int
    anchor_tick: int
    anchor_sim_time: float
    arrival_sim_time: float
    target_tick_offsets: np.ndarray
    base_plan: np.ndarray  # [K, 4] = x, y, sin(yaw), cos(yaw), anchor Base frame
    manipulator_plan: np.ndarray  # [K, >=10], anchor Base frame
    output_space: str = "physical"
    inference_latency_s: float = 0.0
    block_anchor_offsets: np.ndarray | None = None
    io_diagnostics: dict[str, Any] | None = None
    prediction_horizon_ticks: int | None = None
    execution_horizon_ticks: int | None = None
    executable_waypoint_indices: np.ndarray | None = None
    # 投影到单位圆/SO(3) 之前的几何质量，闭环执行器据此拒绝低置信度计划。
    base_yaw_vector_norm: np.ndarray = field(init=False, repr=False)
    eef_rotation6d_row_norm: np.ndarray = field(init=False, repr=False)
    eef_rotation6d_abs_cos: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.output_space != "physical":
            raise ValueError("控制/ghost replay 只接受 output_space='physical' 的计划")
        offsets = _array(self.target_tick_offsets, (None,), "target_tick_offsets").astype(np.int64)
        if offsets.size < 1 or np.any(offsets <= 0) or np.any(np.diff(offsets) <= 0):
            raise ValueError("target_tick_offsets 必须是严格递增正整数")
        base = _array(self.base_plan, (offsets.size, 4), "base_plan").astype(np.float64)
        manipulator = np.asarray(self.manipulator_plan)
        if manipulator.ndim != 2 or manipulator.shape[0] != offsets.size or manipulator.shape[1] < 10:
            raise ValueError(f"manipulator_plan 期望 [K,>=10]，实际为 {manipulator.shape}")
        if not np.isfinite(manipulator).all():
            raise ValueError("manipulator_plan 包含 NaN/Inf")
        yaw_norm = np.linalg.norm(base[:, 2:4], axis=-1)
        if np.any(yaw_norm < 1e-6):
            raise ValueError("Base yaw sin/cos 模长过小")
        rotation_rows = manipulator[:, 3:9].astype(np.float64).reshape(-1, 2, 3)
        rotation_row_norm = np.linalg.norm(rotation_rows, axis=-1)
        if np.any(rotation_row_norm < 1e-6):
            raise ValueError("EEF rotation6D 行向量模长过小")
        rotation_abs_cos = np.abs(
            np.sum(rotation_rows[:, 0] * rotation_rows[:, 1], axis=-1)
            / (rotation_row_norm[:, 0] * rotation_row_norm[:, 1])
        )
        # Flow 回归输出不天然受单位圆约束；控制器只关心 atan2 给出的方向，
        # 因此在解码边界投影回单位圆，避免插值时角度幅值污染 yaw。
        base = base.copy()
        base[:, 2:4] /= yaw_norm[:, None]
        object.__setattr__(self, "target_tick_offsets", offsets)
        object.__setattr__(self, "base_plan", base)
        object.__setattr__(self, "manipulator_plan", manipulator.astype(np.float64))
        object.__setattr__(self, "base_yaw_vector_norm", yaw_norm)
        object.__setattr__(self, "eef_rotation6d_row_norm", rotation_row_norm)
        object.__setattr__(self, "eef_rotation6d_abs_cos", rotation_abs_cos)
        if self.prediction_horizon_ticks is not None:
            prediction_horizon = int(self.prediction_horizon_ticks)
            if prediction_horizon != int(offsets[-1]):
                raise ValueError(
                    "prediction_horizon_ticks 必须等于最后一个 target offset"
                )
            object.__setattr__(self, "prediction_horizon_ticks", prediction_horizon)
        if self.execution_horizon_ticks is not None:
            execution_horizon = int(self.execution_horizon_ticks)
            if not 0 < execution_horizon <= int(offsets[-1]):
                raise ValueError("execution_horizon_ticks 超出计划范围")
            object.__setattr__(self, "execution_horizon_ticks", execution_horizon)
        if self.executable_waypoint_indices is not None:
            executable = _array(
                self.executable_waypoint_indices,
                (None,),
                "executable_waypoint_indices",
            ).astype(np.int64)
            expected = np.flatnonzero(
                offsets
                <= int(
                    self.execution_horizon_ticks
                    if self.execution_horizon_ticks is not None
                    else offsets[-1]
                )
            )
            if not np.array_equal(executable, expected):
                raise ValueError(
                    "executable_waypoint_indices 与 execution horizon 不一致"
                )
            object.__setattr__(self, "executable_waypoint_indices", executable)
        if self.block_anchor_offsets is not None:
            anchors = _array(self.block_anchor_offsets, (None,), "block_anchor_offsets").astype(np.int64)
            if anchors.size < 1 or anchors[0] != 0 or np.any(np.diff(anchors) <= 0):
                raise ValueError("block_anchor_offsets 必须从 0 开始并严格递增")
            object.__setattr__(self, "block_anchor_offsets", anchors)


@dataclass(frozen=True)
class SafetyConfig:
    """阶段 6 的低风险控制边界。"""

    mode: str = "strict"
    # ``smooth`` 始终启用轨迹前馈、低增益反馈以及速度/加速度包络；
    # ``raw`` 仅用于复现实验和观察未经滤波的模型输出。
    controller_mode: str = "smooth"
    control_fps: float = 30.0
    max_base_linear_mps: float = 0.08
    max_base_yaw_rps: float = 0.20
    max_base_linear_accel_mps2: float = 0.80
    max_base_yaw_accel_rps2: float = 1.20
    # 非完整约束底盘不能直接横移；把 Base-frame 横向位置误差转换成小幅 yaw
    # 修正。单位为 (rad/s)/m，并单独限幅以避免 unrestricted 模式重新振荡。
    base_lateral_gain_rps_per_m: float = 2.0
    max_base_lateral_correction_rps: float = 0.15
    max_eef_linear_mps: float = 0.05
    max_eef_angular_rps: float = 0.20
    max_eef_linear_accel_mps2: float = 3.20
    max_eef_angular_accel_rps2: float = 10.0
    base_position_gain_s_inv: float = 2.0
    base_yaw_gain_s_inv: float = 2.0
    eef_position_gain_s_inv: float = 2.0
    eef_rotation_gain_s_inv: float = 2.0
    execute_ticks: int = 2
    plan_timeout_s: float = 0.35
    joint_limit_margin: float = 0.02
    min_base_yaw_vector_norm: float = 0.50
    max_base_yaw_vector_norm: float = 1.50
    min_eef_rotation6d_row_norm: float = 0.50
    max_eef_rotation6d_row_norm: float = 1.50
    max_eef_rotation6d_abs_cos: float = 0.80
    # 工作空间在当前 Base 坐标系中定义，不能使用跨场景不变的 world box。
    workspace_base_lower: tuple[float, float, float] = (-0.30, -0.80, 0.20)
    workspace_base_upper: tuple[float, float, float] = (1.00, 0.80, 1.80)

    def __post_init__(self) -> None:
        if self.mode not in {"strict", "unrestricted"}:
            raise ValueError("mode 必须是 strict 或 unrestricted")
        if self.controller_mode not in {"raw", "smooth"}:
            raise ValueError("controller_mode 必须是 raw 或 smooth")
        positive = (
            self.control_fps,
            self.max_base_linear_mps,
            self.max_base_yaw_rps,
            self.max_base_linear_accel_mps2,
            self.max_base_yaw_accel_rps2,
            self.max_eef_linear_mps,
            self.max_eef_angular_rps,
            self.max_eef_linear_accel_mps2,
            self.max_eef_angular_accel_rps2,
            self.base_position_gain_s_inv,
            self.base_yaw_gain_s_inv,
            self.eef_position_gain_s_inv,
            self.eef_rotation_gain_s_inv,
            self.plan_timeout_s,
        )
        if min(positive) <= 0:
            raise ValueError("安全配置中的频率、速度和超时必须为正数")
        if self.base_lateral_gain_rps_per_m < 0.0:
            raise ValueError("Base 横向纠偏增益不能为负数")
        if self.max_base_lateral_correction_rps < 0.0:
            raise ValueError("Base 横向 yaw 修正上限不能为负数")
        # v2 每次预测未来 48 tick，并按 receding-horizon 只执行前 16 tick。
        # 上限保留到 48，具体执行窗口由运行器与服务返回的契约进一步强校验。
        if not 1 <= self.execute_ticks <= 48:
            raise ValueError("execute_ticks 必须位于 [1,48]")
        if not 0.0 < self.min_base_yaw_vector_norm < self.max_base_yaw_vector_norm:
            raise ValueError("Base yaw 向量模长门限无效")
        if not 0.0 < self.min_eef_rotation6d_row_norm < self.max_eef_rotation6d_row_norm:
            raise ValueError("EEF rotation6D 行模长门限无效")
        if not 0.0 <= self.max_eef_rotation6d_abs_cos < 1.0:
            raise ValueError("EEF rotation6D 正交性门限必须位于 [0,1)")
        if np.any(
            np.asarray(self.workspace_base_lower) >= np.asarray(self.workspace_base_upper)
        ):
            raise ValueError("workspace_base_lower 必须逐维小于 workspace_base_upper")

    @property
    def unrestricted(self) -> bool:
        """是否跳过所有可选软件门禁和裁剪。"""
        return self.mode == "unrestricted"


@dataclass(frozen=True)
class ControlCommand:
    """发往 G1 环境适配器的受限目标；环境侧再执行 IK 与 joint clamp。"""

    base_forward_velocity: float
    base_yaw_velocity: float
    eef_position_target: np.ndarray
    eef_rotation_target: np.ndarray
    hand_target: float
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    emergency_stop: bool = False
    reason: str = "tracking"


@dataclass(frozen=True)
class TaskSpec:
    """阶段 7 中可复现的随机任务初始条件。"""

    seed: int
    scene_index: int
    object_index: int
    object_pose: np.ndarray  # xyz + yaw
    initial_base_pose: np.ndarray  # x, y, yaw
    goal_pose: np.ndarray  # xyz + yaw
    instruction: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "object_pose", _array(self.object_pose, (4,), "object_pose"))
        object.__setattr__(
            self, "initial_base_pose", _array(self.initial_base_pose, (3,), "initial_base_pose")
        )
        object.__setattr__(self, "goal_pose", _array(self.goal_pose, (4,), "goal_pose"))
