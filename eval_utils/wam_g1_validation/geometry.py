"""WAM 计划的行式 rotation6D、锚点变换和安全插值。"""

from __future__ import annotations

import numpy as np


def wrap_angle(value: float | np.ndarray) -> float | np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def yaw_matrix(yaw: float) -> np.ndarray:
    cosine, sine = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def matrix_to_rpy(matrix: np.ndarray) -> np.ndarray:
    """旋转矩阵转 XYZ fixed-axis RPY，与训练数据转换脚本保持一致。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"rotation matrix 必须为有限 [3,3]，实际为 {matrix.shape}")
    roll = np.arctan2(
        matrix[2, 1],
        matrix[2, 2],
    )
    pitch = np.arctan2(
        -matrix[2, 0],
        np.sqrt(matrix[2, 1] ** 2 + matrix[2, 2] ** 2),
    )
    yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
    return np.asarray([roll, pitch, yaw], dtype=np.float64)


def rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """XYZ fixed-axis RPY 转旋转矩阵，支持 ``[...,3]`` 批量输入。"""
    rpy = np.asarray(rpy, dtype=np.float64)
    if rpy.shape[-1:] != (3,) or not np.isfinite(rpy).all():
        raise ValueError(f"rpy 必须为有限 [...,3]，实际为 {rpy.shape}")
    roll, pitch, yaw = np.moveaxis(rpy, -1, 0)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    matrix = np.empty(rpy.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = cy * cp
    matrix[..., 0, 1] = cy * sp * sr - sy * cr
    matrix[..., 0, 2] = cy * sp * cr + sy * sr
    matrix[..., 1, 0] = sy * cp
    matrix[..., 1, 1] = sy * sp * sr + cy * cr
    matrix[..., 1, 2] = sy * sp * cr - cy * sr
    matrix[..., 2, 0] = -sp
    matrix[..., 2, 1] = cp * sr
    matrix[..., 2, 2] = cp * cr
    return matrix


def pose_world_to_base(
    base_pose: np.ndarray,
    position_world: np.ndarray,
    rotation_world: np.ndarray,
    base_height: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """把世界系 EEF pose 转成训练数据使用的当前 Base 局部坐标系。"""
    base_pose = np.asarray(base_pose, dtype=np.float64)
    position_world = np.asarray(position_world, dtype=np.float64)
    rotation_world = np.asarray(rotation_world, dtype=np.float64)
    if base_pose.shape != (3,):
        raise ValueError(f"base_pose 期望 [x,y,yaw]，实际为 {base_pose.shape}")
    if position_world.shape != (3,):
        raise ValueError(f"position_world 期望 [3]，实际为 {position_world.shape}")
    if rotation_world.shape != (3, 3):
        raise ValueError(f"rotation_world 期望 [3,3]，实际为 {rotation_world.shape}")
    if not (
        np.isfinite(base_pose).all()
        and np.isfinite(position_world).all()
        and np.isfinite(rotation_world).all()
    ):
        raise ValueError("Base/EEF pose 包含 NaN/Inf")

    base_rotation = yaw_matrix(float(base_pose[2]))
    if not np.isfinite(base_height):
        raise ValueError("base_height 必须是有限值")
    base_origin = np.asarray([base_pose[0], base_pose[1], base_height], dtype=np.float64)
    position_base = (position_world - base_origin) @ base_rotation
    rotation_base = base_rotation.T @ rotation_world
    return position_base, project_rotation(rotation_base)


def normalize_rows(vector: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(norm <= eps):
        raise ValueError("rotation6D 包含退化向量")
    return vector / norm


def rotation6d_rows_to_matrix(value: np.ndarray) -> np.ndarray:
    """按 DreamZero 仓库约定，将旋转矩阵前两行投影到 SO(3)。"""
    value = np.asarray(value, dtype=np.float64)
    if value.shape[-1] != 6 or not np.isfinite(value).all():
        raise ValueError(f"rotation6D 期望 [...,6] 有限值，实际为 {value.shape}")
    rows = value.reshape(*value.shape[:-1], 2, 3)
    first = normalize_rows(rows[..., 0, :])
    second_raw = rows[..., 1, :] - np.sum(
        rows[..., 1, :] * first, axis=-1, keepdims=True
    ) * first
    second = normalize_rows(second_raw)
    third = normalize_rows(np.cross(first, second))
    second = normalize_rows(np.cross(third, first))
    return np.stack([first, second, third], axis=-2)


def matrix_to_rotation6d_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"旋转矩阵形状错误: {matrix.shape}")
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def project_rotation(matrix: np.ndarray) -> np.ndarray:
    """使用 SVD 将数值旋转投影回 det=+1 的 SO(3)。"""
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    result = u @ vt
    if np.linalg.det(result) < 0:
        u[:, -1] *= -1
        result = u @ vt
    return result


def so3_error_vector(target: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """返回小角度控制使用的 world-frame SO(3) error vector。"""
    relative = np.asarray(target) @ np.asarray(actual).T
    return 0.5 * np.asarray(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    )


def interpolate_rotation(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    """短弧 axis-angle 插值；阶段 6 的小步执行不依赖 scipy。"""
    fraction = float(np.clip(fraction, 0.0, 1.0))
    relative = np.asarray(second) @ np.asarray(first).T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-8:
        return project_rotation((1.0 - fraction) * first + fraction * second)
    axis = np.asarray(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    ) / (2.0 * np.sin(angle))
    scaled = axis * angle * fraction
    theta = float(np.linalg.norm(scaled))
    if theta < 1e-8:
        delta = np.eye(3)
    else:
        unit = scaled / theta
        skew = np.asarray(
            [[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]]
        )
        delta = np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)
    return project_rotation(delta @ first)


def plan_targets_world(
    anchor_base_pose: np.ndarray,
    base_plan: np.ndarray,
    manipulator_plan: np.ndarray,
    anchor_base_height: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 Base/EEF 两路计划从同一不可变 anchor Base frame 转到世界系。"""
    anchor_base_pose = np.asarray(anchor_base_pose, dtype=np.float64)
    anchor_xy = anchor_base_pose[:2]
    anchor_yaw = float(anchor_base_pose[2])
    anchor_rotation = yaw_matrix(anchor_yaw)

    base_plan = np.asarray(base_plan, dtype=np.float64)
    yaw_unit = base_plan[:, 2:4] / np.linalg.norm(base_plan[:, 2:4], axis=-1, keepdims=True)
    relative_yaw = np.arctan2(yaw_unit[:, 0], yaw_unit[:, 1])
    base_world = np.empty((base_plan.shape[0], 3), dtype=np.float64)
    base_world[:, :2] = base_plan[:, :2] @ anchor_rotation[:2, :2].T + anchor_xy
    base_world[:, 2] = wrap_angle(anchor_yaw + relative_yaw)

    manipulator_plan = np.asarray(manipulator_plan, dtype=np.float64)
    eef_position_world = (
        manipulator_plan[:, :3] @ anchor_rotation.T
        + np.asarray([anchor_xy[0], anchor_xy[1], anchor_base_height])
    )
    eef_rotation_anchor = rotation6d_rows_to_matrix(manipulator_plan[:, 3:9])
    eef_rotation_world = np.einsum("ij,kjl->kil", anchor_rotation, eef_rotation_anchor)
    return base_world, eef_position_world, eef_rotation_world


def limit_norm(value: np.ndarray, maximum: float) -> tuple[np.ndarray, bool]:
    value = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= maximum or norm < 1e-12:
        return value, False
    return value * (maximum / norm), True
