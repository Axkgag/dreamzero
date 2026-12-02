"""MobileManiBench GT 轨迹 oracle，用于隔离验证 main Isaac 控制栈。"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import PlanRequest, WamPlan
from .geometry import matrix_to_rotation6d_rows, rpy_to_matrix, wrap_angle, yaw_matrix


class GtTrajectoryClient:
    """把记录的 GT world trajectory 重编码到每次实际 Base anchor。

    这样经过现有 ``plan_targets_world`` 后仍得到数据集记录的绝对 world
    Base/EEF 目标，可以独立验证 executor、BaseController、IK 和 PhysX，而
    不把 WAM 的预测误差混入测试。
    """

    def __init__(
        self,
        *,
        robot_base: np.ndarray,
        robot_hand: np.ndarray,
        robot_joint: np.ndarray,
        hand_joint_index: int,
        target_tick_offsets: np.ndarray,
        plan_stride: int,
        start_frame: int = 0,
    ) -> None:
        self.robot_base = np.asarray(robot_base, dtype=np.float64)
        self.robot_hand = np.asarray(robot_hand, dtype=np.float64)
        self.robot_joint = np.asarray(robot_joint, dtype=np.float64)
        self.hand_joint_index = int(hand_joint_index)
        self.target_tick_offsets = np.asarray(target_tick_offsets, dtype=np.int64)
        self.plan_stride = int(plan_stride)
        self.start_frame = int(start_frame)
        if self.robot_base.ndim != 2 or self.robot_base.shape[1] < 6:
            raise ValueError("GT robot_base 必须是 [T,>=6]")
        if self.robot_hand.shape != self.robot_base.shape:
            raise ValueError("GT robot_hand 必须与 robot_base 同为 [T,12]")
        if self.robot_joint.ndim != 3 or self.robot_joint.shape[0] != len(self.robot_base):
            raise ValueError("GT robot_joint 必须是 [T,J,D]")
        if not 0 <= self.hand_joint_index < self.robot_joint.shape[1]:
            raise ValueError("GT hand joint index 越界")
        if (
            self.target_tick_offsets.ndim != 1
            or not len(self.target_tick_offsets)
            or np.any(self.target_tick_offsets <= 0)
            or np.any(np.diff(self.target_tick_offsets) <= 0)
        ):
            raise ValueError("GT target_tick_offsets 必须为严格递增正整数")
        if self.plan_stride <= 0 or not 0 <= self.start_frame < len(self.robot_base):
            raise ValueError("GT plan_stride/start_frame 无效")
        self.episode_id: int | None = None
        self.semantic_anchor_frame = self.start_frame

    @classmethod
    def from_state_infos(
        cls,
        path: Path,
        *,
        hand_joint_index: int,
        target_tick_offsets: np.ndarray,
        plan_stride: int,
        start_frame: int = 0,
    ) -> "GtTrajectoryClient":
        with Path(path).open("rb") as handle:
            data: dict[str, Any] = pickle.load(handle)
        return cls(
            robot_base=data["robot_base"],
            robot_hand=data["robot_hand"],
            robot_joint=data["robot_joint"],
            hand_joint_index=hand_joint_index,
            target_tick_offsets=target_tick_offsets,
            plan_stride=plan_stride,
            start_frame=start_frame,
        )

    def reset(self, episode_id: int) -> None:
        self.episode_id = int(episode_id)
        self.semantic_anchor_frame = self.start_frame

    def infer(self, request: PlanRequest) -> WamPlan:
        started = time.perf_counter()
        if self.episode_id is None or int(request.episode_id) != self.episode_id:
            raise ValueError("GT oracle 必须先使用相同 episode_id reset")
        anchor_frame = int(self.semantic_anchor_frame)
        raw_targets = anchor_frame + self.target_tick_offsets
        target_frames = np.minimum(raw_targets, len(self.robot_base) - 1)

        anchor_pose = np.asarray(request.anchor_base_pose, dtype=np.float64)
        anchor_rotation = yaw_matrix(float(anchor_pose[2]))
        future_base = self.robot_base[target_frames]
        base_plan = np.empty((len(target_frames), 4), dtype=np.float64)
        base_plan[:, :2] = (
            future_base[:, :2] - anchor_pose[None, :2]
        ) @ anchor_rotation[:2, :2]
        relative_yaw = wrap_angle(future_base[:, 5] - anchor_pose[2])
        base_plan[:, 2] = np.sin(relative_yaw)
        base_plan[:, 3] = np.cos(relative_yaw)

        future_hand = self.robot_hand[target_frames]
        anchor_origin = np.asarray(
            [anchor_pose[0], anchor_pose[1], request.anchor_base_height],
            dtype=np.float64,
        )
        manipulator_plan = np.zeros((len(target_frames), 10), dtype=np.float64)
        manipulator_plan[:, :3] = (
            future_hand[:, :3] - anchor_origin[None]
        ) @ anchor_rotation
        future_rotation_world = rpy_to_matrix(future_hand[:, 3:6])
        future_rotation_anchor = np.einsum(
            "ij,kjl->kil", anchor_rotation.T, future_rotation_world
        )
        manipulator_plan[:, 3:9] = matrix_to_rotation6d_rows(
            future_rotation_anchor
        )
        manipulator_plan[:, 9] = self.robot_joint[
            target_frames, self.hand_joint_index, 0
        ]

        self.semantic_anchor_frame += self.plan_stride
        return WamPlan(
            request_id=request.request_id,
            episode_id=request.episode_id,
            anchor_tick=request.anchor_tick,
            anchor_sim_time=request.anchor_sim_time,
            arrival_sim_time=request.anchor_sim_time,
            target_tick_offsets=self.target_tick_offsets.copy(),
            base_plan=base_plan,
            manipulator_plan=manipulator_plan,
            output_space="physical",
            inference_latency_s=time.perf_counter() - started,
            block_anchor_offsets=np.asarray([0], dtype=np.int64),
            io_diagnostics={
                "plan_source": "dataset_gt_oracle",
                "semantic_anchor_frame": anchor_frame,
                "target_frame_indices": target_frames,
                "target_frames_clamped": raw_targets >= len(self.robot_base),
                "output_contract_pass": True,
            },
        )
