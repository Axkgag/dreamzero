#!/usr/bin/env python3
"""使用 multiblock-wamv2 checkpoint 对 G1 做同步 stop-and-plan 闭环验证。

该脚本运行在 ``lyh-wam`` 容器的 ``internutopia`` 环境中。DreamZero 模型运行在
宿主机独立 Python 3.11 进程中，二者通过 ``wam_g1_plan_v2_receding`` 协议通信。

每次 WAM 预测未来 48 个 30 Hz 控制 tick，只执行前 16 tick；推理期间仿真暂停。
每个执行 tick 都采集真实 head/wrist RGB 和当前 Base-relative EEF 状态。下次请求只
提交这 16 条新观测，服务端用累计真实历史重建 KV cache，绝不写入预测 RGB。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any


DREAMZERO_ROOT = Path(__file__).resolve().parents[2]
MOBILEMANIBENCH_ROOT = Path(
    os.environ.get("MOBILEMANIBENCH_ROOT", "/data/yihao/codes/MobileManiBench")
).expanduser().resolve()
for source_root in (DREAMZERO_ROOT, MOBILEMANIBENCH_ROOT):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
PROJECT_ROOT = MOBILEMANIBENCH_ROOT
os.environ.setdefault(
    "MOBILEMANIBENCH_ASSET_DIR", str(MOBILEMANIBENCH_ROOT / "Assets")
)
os.environ.setdefault(
    "ISAACLAB_TASKS_EXTRA_BLACKLIST",
    "manager_based.manipulation.stack.config.franka,direct.shadow_hand",
)

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Isaac-G1-Robot-Direct-v0")
    parser.add_argument("--config", default="train_g1_robot_open_best_0.yaml")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT
        / "datasets/MobileManipVLA_dreamzero_g1_5tasks/g1",
    )
    parser.add_argument(
        "--plan-stats",
        type=Path,
        default=None,
        help="当前 checkpoint 使用的计划统计；multiblock 必须传 dynamic_plan_stats 文件。",
    )
    parser.add_argument("--episode-index", type=int, default=71243)
    parser.add_argument(
        "--dreamzero-root",
        type=Path,
        default=DREAMZERO_ROOT,
    )
    parser.add_argument(
        "--wam-backend", choices=("websocket", "mock", "gt"), default="websocket"
    )
    parser.add_argument(
        "--gt-state-infos",
        type=Path,
        default=None,
        help="GT oracle 使用的 state_infos.pkl；默认读取选定 episode 的 reference。",
    )
    parser.add_argument("--gt-start-frame", type=int, default=0)
    parser.add_argument(
        "--initial-frame-index",
        type=int,
        default=0,
        help="从 episode 轨迹恢复的初始观测帧；默认严格恢复训练 frame 0。",
    )
    parser.add_argument(
        "--initial-state-source",
        choices=("dataset_frame", "reset_metadata"),
        default="dataset_frame",
        help="dataset_frame 恢复完整 frame joint state；reset_metadata 仅用于旧实现 A/B。",
    )
    parser.add_argument(
        "--initial-state-validation",
        choices=("strict", "warn"),
        default="strict",
        help="strict 在 frame 0 状态/相机外参超阈值时拒绝开始闭环。",
    )
    # lyh-wam 使用 host network，容器与宿主机共享 127.0.0.1。
    parser.add_argument("--wam-host", default="127.0.0.1")
    parser.add_argument("--wam-port", type=int, default=8000)
    parser.add_argument("--max-plans", type=int, default=3)
    parser.add_argument(
        "--execute-ticks",
        type=int,
        default=16,
        help="v2 receding-horizon 固定执行窗口；必须与 checkpoint 的 16 tick 一致。",
    )
    parser.add_argument(
        "--safety-mode",
        choices=("strict", "unrestricted"),
        default="unrestricted",
        help=(
            "strict 启用输出/动态/速度/workspace/joint 软件门禁；"
            "unrestricted 仅保留有限值、形状和 IK 可计算性要求。"
        ),
    )
    parser.add_argument("--warmup-ticks", type=int, default=8)
    parser.add_argument("--post-hold-ticks", type=int, default=16)
    # 默认值来自 smoke v2 两条 GT 轨迹的约 q99，而非旧版过度保守常数。
    parser.add_argument("--max-base-linear-mps", type=float, default=0.22)
    parser.add_argument("--max-base-yaw-rps", type=float, default=0.22)
    parser.add_argument("--base-lateral-gain-rps-per-m", type=float, default=2.0)
    parser.add_argument(
        "--max-base-lateral-correction-rps", type=float, default=0.15
    )
    parser.add_argument("--max-eef-linear-mps", type=float, default=0.35)
    parser.add_argument("--max-eef-angular-rps", type=float, default=0.65)
    parser.add_argument(
        "--controller-mode",
        choices=("smooth", "raw"),
        default="smooth",
        help="smooth 使用 PCHIP、轨迹前馈、小增益反馈及速度/加速度包络。",
    )
    parser.add_argument("--max-base-linear-accel-mps2", type=float, default=0.80)
    parser.add_argument("--max-base-yaw-accel-rps2", type=float, default=1.20)
    parser.add_argument("--max-eef-linear-accel-mps2", type=float, default=3.20)
    parser.add_argument("--max-eef-angular-accel-rps2", type=float, default=10.0)
    parser.add_argument("--base-position-gain-s-inv", type=float, default=2.0)
    parser.add_argument("--base-yaw-gain-s-inv", type=float, default=2.0)
    parser.add_argument("--eef-position-gain-s-inv", type=float, default=2.0)
    parser.add_argument("--eef-rotation-gain-s-inv", type=float, default=2.0)
    # G1 USD 使用 position actuator；从当前实测 joint/EEF 生成的单步 target
    # 只能实现目标速度的一部分。lead 只放大当前一步，不在历史 target 上积分。
    parser.add_argument("--base-forward-actuator-lead", type=float, default=4.8)
    parser.add_argument("--base-yaw-actuator-lead", type=float, default=6.8)
    parser.add_argument("--eef-position-actuator-lead", type=float, default=3.2)
    parser.add_argument("--eef-rotation-actuator-lead", type=float, default=3.2)
    # 必须按官方数据集的 520x520 投影采集，再交给 checkpoint 保存的训练
    # transform 缩放到 320x160。直接用模型尺寸渲染会改变相机纵向视场，
    # 不等价于先按官方内参采集、再做图像后处理。
    parser.add_argument("--camera-width", type=int, default=520)
    parser.add_argument("--camera-height", type=int, default=520)
    parser.add_argument("--mosaic-camera-height", type=int, default=176)
    parser.add_argument("--overview-width", type=int, default=640)
    parser.add_argument("--overview-height", type=int, default=360)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument(
        "--renderer-gpu-index",
        type=int,
        default=None,
        help=(
            "Kit/Vulkan 使用的宿主机物理 GPU index。使用 CUDA_VISIBLE_DEVICES "
            "时，physics/device 可为逻辑 cuda:0，而 renderer 仍需物理 index。"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/wam_g1_v2_stop_and_plan",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if min(
        args.max_plans,
        args.execute_ticks,
        args.camera_width,
        args.camera_height,
        args.mosaic_camera_height,
        args.overview_width,
        args.overview_height,
        args.video_fps,
    ) <= 0:
        parser.error("计划数、tick 数、分辨率和 FPS 必须为正数")
    if args.execute_ticks != 16:
        parser.error("multiblock-wamv2 同步闭环要求 --execute-ticks=16")
    if args.safety_mode == "strict":
        dynamics_path = (
            DREAMZERO_ROOT
            / "eval_utils/wam_g1_validation/data/mobilemanibench_g1_plan_dynamics.json"
        )
        if not dynamics_path.is_file():
            parser.error(
                "strict 模式缺少 v2 runtime dynamics 统计；需包含 offsets "
                "[1,2,4,8,16,32,48]。当前可先使用 --safety-mode unrestricted。"
            )
    if args.gt_start_frame < 0:
        parser.error("--gt-start-frame 不能为负数")
    if args.initial_frame_index < 0:
        parser.error("--initial-frame-index 不能为负数")
    if min(
        args.base_forward_actuator_lead,
        args.base_yaw_actuator_lead,
        args.eef_position_actuator_lead,
        args.eef_rotation_actuator_lead,
    ) <= 0.0:
        parser.error("actuator lead 必须为正数")
    args.enable_cameras = True
    # 必须作为 SimulationApp launch config 传入，而不能只依赖追加到命令行末尾的
    # Kit 参数。否则 GPU foundation/CUDA interop 可能先按默认 multi-GPU 模式
    # 初始化容器内其它可见卡，再读取覆盖参数，并被满载卡拖成 OOM。
    args.multi_gpu = False
    if str(args.device).startswith("cuda:"):
        logical_gpu = int(str(args.device).split(":", maxsplit=1)[1])
        renderer_gpu = (
            logical_gpu
            if args.renderer_gpu_index is None
            else int(args.renderer_gpu_index)
        )
        if renderer_gpu < 0:
            parser.error("--renderer-gpu-index 不能为负数")
        renderer = (
            f"--/renderer/activeGpu={renderer_gpu} "
            "--/renderer/multiGpu/enabled=false"
        )
        args.kit_args = f"{args.kit_args} {renderer}".strip()
    return args


ARGS = parse_args()
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app

import cv2
import gymnasium as gym
import numpy as np
import torch
from pxr import Gf, UsdGeom

from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_tasks.utils import parse_env_cfg
from unimanip.utils.config_utils import update_env_cfg
from unimanip.utils.general_utils import PARTNET_ANALYSIS, SCENE_ANALYSIS, load_yaml


def json_value(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return json_value(dataclasses.asdict(value))
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_dataset_io_contract(
    dataset_root: Path, plan_stats_path: Path | None = None
) -> dict[str, Any]:
    """读取训练数据真正使用的相机、状态、时间与计划契约。"""
    meta = dataset_root / "meta"
    info = read_json(meta / "info.json")
    calibration = read_json(meta / "calibration.json")
    extensions = read_json(meta / "extensions.json")
    selected_plan_stats = (
        plan_stats_path.resolve()
        if plan_stats_path is not None
        else (meta / "plan_stats.json").resolve()
    )
    plan_stats = read_json(selected_plan_stats)
    state_stats = read_json(meta / "stats.json")["observation.state"]
    schema = read_json(meta / "robot_schema.json")
    expected_offsets = [1, 2, 4, 8, 16, 32, 48]
    expected_anchors = [0, 48, 96, 144]
    expected_global_offsets = [
        anchor + offset for anchor in expected_anchors for offset in expected_offsets
    ]

    head_shape = info["features"]["observation.images.head"]["shape"]
    wrist_shape = info["features"]["observation.images.wrist"]["shape"]
    camera_width = int(calibration["cameras"]["head"]["width"])
    camera_height = int(calibration["cameras"]["head"]["height"])
    checks = {
        "head_shape_matches_calibration": list(head_shape) == [camera_height, camera_width, 3],
        "wrist_shape_matches_head": list(wrist_shape) == list(head_shape),
        "head_wrist_calibration_match": calibration["cameras"]["head"]
        == calibration["cameras"]["wrist"]
        or (
            calibration["cameras"]["head"]["width"]
            == calibration["cameras"]["wrist"]["width"]
            and calibration["cameras"]["head"]["height"]
            == calibration["cameras"]["wrist"]["height"]
            and calibration["cameras"]["head"]["focal_length"]
            == calibration["cameras"]["wrist"]["focal_length"]
            and calibration["cameras"]["head"]["horizontal_aperture"]
            == calibration["cameras"]["wrist"]["horizontal_aperture"]
        ),
        "control_fps_matches_plan_stats": float(extensions["time"]["control_fps"])
        == float(plan_stats["control_fps"]),
        # extensions.json 描述的是旧单帧计划；multiblock checkpoint 的动态
        # stats 是更具体的训练契约，因此只保留差异供审计，不将其误报为通过。
        "legacy_extension_offsets_match_selected_stats": list(
            extensions["action_plan"]["waypoint_offsets"]
        )
        == list(plan_stats["plan_time_offsets"]),
        "base_encoding_matches": list(extensions["action_plan"]["base_encoding"])
        == ["x_m", "y_m", "sin_yaw", "cos_yaw"],
        "eef_link_matches": str(calibration["source_eef_link"])
        == str(schema["source_eef_link"]),
        "state_semantics_base_relative": "relative to current base"
        in str(extensions["core_compatibility"]["core_state"]),
        "v2_plan_offsets_match": list(plan_stats["plan_time_offsets"])
        == expected_offsets,
        "v2_block_anchors_match": list(plan_stats.get("block_anchor_offsets", []))
        == expected_anchors,
        "v2_global_offsets_match": list(plan_stats.get("global_plan_offsets", []))
        == expected_global_offsets,
        "v2_coordinate_frame_match": str(plan_stats.get("coordinate_frame", ""))
        == "each_block_anchor_base",
        "v2_eef_rotation_match": str(
            plan_stats.get("eef_rotation_representation", "")
        )
        == "anchor_base_rotation6d",
        "v2_control_fps_match": float(plan_stats["control_fps"]) == 30.0,
    }
    required_checks = {
        name: passed
        for name, passed in checks.items()
        if name != "legacy_extension_offsets_match_selected_stats"
    }
    failed = [name for name, passed in required_checks.items() if not passed]
    if failed:
        raise ValueError(f"训练数据 I/O 契约不一致: {failed}")
    return {
        "camera": {
            "width": camera_width,
            "height": camera_height,
            "channels": 3,
            "focal_length": float(calibration["cameras"]["head"]["focal_length"]),
            "horizontal_aperture": float(
                calibration["cameras"]["head"]["horizontal_aperture"]
            ),
            "color_order": "RGB",
        },
        "state": {
            "shape": [6],
            "semantics": "eef_pose_in_current_base_xyz_rpy",
            "q01": state_stats["q01"],
            "q99": state_stats["q99"],
        },
        "time": {
            "control_fps": float(extensions["time"]["control_fps"]),
            "media_fps": float(info["media_fps"]),
            "model_video_fps": 5.0,
            "video_sample_stride_control_ticks": 6,
        },
        "plan": {
            "stats_source": str(selected_plan_stats),
            "offsets": plan_stats["plan_time_offsets"],
            "block_anchor_offsets": plan_stats.get("block_anchor_offsets"),
            "global_plan_offsets": plan_stats.get("global_plan_offsets"),
            "legacy_extension_offsets": extensions["action_plan"]["waypoint_offsets"],
            "base_encoding": extensions["action_plan"]["base_encoding"],
            "manipulator_encoding": extensions["action_plan"]["manipulator_encoding"],
            "normalization_policy": plan_stats["normalization_policy"],
            "coordinate_frame": plan_stats["coordinate_frame"],
            "eef_rotation_representation": plan_stats[
                "eef_rotation_representation"
            ],
        },
        "checks": checks,
    }


def read_episode(dataset_root: Path, episode_index: int) -> tuple[dict[str, Any], str]:
    source_path = dataset_root / "meta/source_episodes.jsonl"
    episode_path = dataset_root / "meta/episodes.jsonl"
    source = None
    with source_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["episode_index"]) == episode_index:
                source = row
                break
    if source is None:
        raise KeyError(f"source_episodes.jsonl 中不存在 episode {episode_index}")
    instruction = str(source["scene"]["task"])
    with episode_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if int(row["episode_index"]) == episode_index:
                tasks = row.get("tasks", [])
                if tasks:
                    instruction = str(tasks[0])
                break
    return source, instruction


def load_reference_state(
    dataset_root: Path, episode_index: int
) -> tuple[dict[str, Any], Path]:
    """优先读取原始 state_infos；缺失时从转换后的 parquet 恢复控制必需字段。"""
    reference_path = (
        dataset_root / "reference" / f"episode_{episode_index:06d}" / "state_infos.pkl"
    )
    if reference_path.is_file():
        with reference_path.open("rb") as handle:
            state = pickle.load(handle)
        if not isinstance(state, dict):
            raise TypeError(f"state_infos 必须是 dict：{reference_path}")
        return state, reference_path

    import pyarrow.parquet as pq

    info = read_json(dataset_root / "meta/info.json")
    chunk_size = int(info.get("chunks_size", info.get("chunk_size", 1000)))
    parquet_path = dataset_root / str(info["data_path"]).format(
        episode_chunk=episode_index // chunk_size,
        episode_index=episode_index,
    )
    table = pq.read_table(
        parquet_path,
        columns=[
            "observation.base.world",
            "observation.eef.world",
            "observation.robot_joint",
            "observation.camera.head.pose_world",
            "observation.camera.wrist.pose_world",
        ],
    )
    robot_joint = np.asarray(
        table["observation.robot_joint"].to_pylist(), dtype=np.float32
    )
    joint_count = int(
        read_json(dataset_root / "meta/robot_schema.json")["joint_count"]
    )
    return {
        "robot_base": np.asarray(
            table["observation.base.world"].to_pylist(), dtype=np.float32
        ),
        "robot_hand": np.asarray(
            table["observation.eef.world"].to_pylist(), dtype=np.float32
        ),
        "robot_joint": robot_joint.reshape(len(robot_joint), joint_count, 3),
        "camera_head_pose": np.asarray(
            table["observation.camera.head.pose_world"].to_pylist(), dtype=np.float32
        ),
        "camera_arm_pose": np.asarray(
            table["observation.camera.wrist.pose_world"].to_pylist(), dtype=np.float32
        ),
    }, parquet_path


def partnet_object_name(episode: dict[str, Any]) -> tuple[str, int]:
    taxonomy = episode["source_taxonomy"]
    group = str(taxonomy["object_group"])
    asset_id = None
    encoded = None
    for value in reversed(taxonomy.get("object_path_parts", [])):
        text = str(value)
        prefix = text.split("-joint_", maxsplit=1)[0]
        if prefix.isdigit() and prefix != "0000":
            asset_id = prefix
            encoded = text
            break
    if asset_id is None or encoded is None:
        raise ValueError("无法从 source_taxonomy 解析 PartNet 资产")
    candidates = list(PARTNET_ANALYSIS[group].keys())
    exact = encoded.replace("-", "/")
    name = exact if exact in candidates else next(
        (candidate for candidate in candidates if candidate.split("/", 1)[0] == asset_id),
        None,
    )
    if name is None:
        raise KeyError(f"analysis_partnet.yaml 中不存在 {group}/{asset_id}")
    return name, candidates.index(name)


def room_index(episode: dict[str, Any], object_group: str) -> int:
    source = episode["scene"]["room_infos"]
    place = str(SCENE_ANALYSIS["object"]["partnet"][object_group]["place"])
    normalized_group = {
        "GenieSimAssets": "GenieSim",
        "Isaac": "IsaacSim",
    }.get(str(source.get("group")), str(source.get("group")))
    candidates: list[dict[str, Any]] = []
    for group, room_names in SCENE_ANALYSIS["room"].items():
        for name, rows in room_names.items():
            for row in rows:
                if (place in row["types"] or object_group in row["types"]) and str(
                    row["split"]
                ) == str(source["split"]):
                    item = dict(row)
                    item.update(group=group, name=name)
                    candidates.append(item)
    for index, candidate in enumerate(candidates):
        if candidate["group"] == normalized_group and candidate["name"] == source["name"]:
            return index
    raise KeyError(
        f"未找到 room_id: split={source['split']} group={normalized_group} name={source['name']}"
    )


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    norm = max(float(np.linalg.norm([w, x, y, z])), 1e-12)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        result = np.asarray(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(1 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2
            result = np.asarray(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif index == 1:
            scale = math.sqrt(1 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2
            result = np.asarray(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = math.sqrt(1 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2
            result = np.asarray(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    return result / max(float(np.linalg.norm(result)), 1e-12)


def multiply_quaternions(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Hamilton product，输入输出均为 wxyz。"""
    aw, ax, ay, az = np.asarray(first, dtype=np.float64)
    bw, bx, by, bz = np.asarray(second, dtype=np.float64)
    return np.asarray(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quaternion_angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= max(float(np.linalg.norm(first)), 1e-12)
    second /= max(float(np.linalg.norm(second)), 1e-12)
    return float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(first, second)), 0.0, 1.0))))


def extrapolate_rotation(
    actual: np.ndarray, target: np.ndarray, gain: float
) -> np.ndarray:
    """沿 actual->target 的短弧放大单步 actuator target。"""
    relative = np.asarray(target, dtype=np.float64) @ np.asarray(
        actual, dtype=np.float64
    ).T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-10:
        return np.asarray(target, dtype=np.float64).copy()
    sine = float(np.sin(angle))
    if abs(sine) < 1e-8:
        return np.asarray(target, dtype=np.float64).copy()
    axis = np.asarray(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    ) / (2.0 * sine)
    scaled = axis * min(angle * float(gain), 0.25)
    theta = float(np.linalg.norm(scaled))
    unit = scaled / max(theta, 1e-12)
    skew = np.asarray(
        [
            [0.0, -unit[2], unit[1]],
            [unit[2], 0.0, -unit[0]],
            [-unit[1], unit[0], 0.0],
        ]
    )
    delta = np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)
    return delta @ np.asarray(actual, dtype=np.float64)


def matrix_to_rpy(matrix: np.ndarray) -> np.ndarray:
    pitch = float(np.arctan2(-matrix[2, 0], np.hypot(matrix[0, 0], matrix[1, 0])))
    roll = float(np.arctan2(matrix[2, 1], matrix[2, 2]))
    yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    return np.asarray([roll, pitch, yaw], dtype=np.float32)


def rgb_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    image = np.asarray(value)
    if image.ndim == 4:
        image = image[0]
    image = image[..., :3]
    if image.dtype != np.uint8:
        scale = 255.0 if np.issubdtype(image.dtype, np.floating) and image.max() <= 1 else 1.0
        image = np.clip(image * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def target_record(
    target: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None,
) -> dict[str, Any] | None:
    if target is None:
        return None
    return {
        "base_pose_world": target[0],
        "eef_position_world": target[1],
        "eef_rotation_world": target[2],
        "hand_target": target[3],
    }


class MosaicRecorder:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = ARGS.overview_width
        self.height = ARGS.overview_height + ARGS.mosaic_camera_height
        self.writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(ARGS.video_fps),
            (self.width, self.height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"无法创建视频: {path}")
        self.frames = 0

    @staticmethod
    def label(image: np.ndarray, text: str) -> None:
        cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4)
        cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)

    def add(self, overview: Any, head: Any, wrist: Any, label: str) -> None:
        overview_rgb = cv2.resize(
            rgb_numpy(overview), (ARGS.overview_width, ARGS.overview_height)
        )
        left_width = self.width // 2
        head_rgb = cv2.resize(rgb_numpy(head), (left_width, ARGS.mosaic_camera_height))
        wrist_rgb = cv2.resize(
            rgb_numpy(wrist), (self.width - left_width, ARGS.mosaic_camera_height)
        )
        self.label(overview_rgb, label)
        self.label(head_rgb, "G1 Head RGB")
        self.label(wrist_rgb, "G1 Wrist RGB")
        canvas = np.vstack([overview_rgb, np.hstack([head_rgb, wrist_rgb])])
        self.writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        self.frames += 1

    def close(self) -> None:
        self.writer.release()


class IsaacG1Adapter:
    """把 WAM 的受限 Base/EEF/hand 目标转换为 G1 actuator + 差分 IK。"""

    def __init__(
        self,
        episode: dict[str, Any],
        instruction: str,
        output_dir: Path,
        reference_state: dict[str, Any],
        initial_frame_index: int,
    ):
        self.episode = episode
        self.instruction = instruction
        self.output_dir = output_dir
        self.reference_state = reference_state
        self.initial_frame_index = int(initial_frame_index)
        if not 0 <= self.initial_frame_index < len(reference_state["robot_joint"]):
            raise ValueError(
                f"initial frame {self.initial_frame_index} 超出轨迹长度 "
                f"{len(reference_state['robot_joint'])}"
            )
        self.schema = read_json(ARGS.dataset_root.resolve() / "meta/robot_schema.json")
        self.env = None
        self.raw = None
        self.tick = 0
        self.video = MosaicRecorder(output_dir / "wam_g1_v2_stop_and_plan.mp4")
        self.video_rows: list[dict[str, Any]] = []
        self._make_environment()

    def _external_config(self) -> dict[str, Any]:
        external = load_yaml(
            str(PROJECT_ROOT / "unimanip/configs/train" / ARGS.config)
        )
        taxonomy = self.episode["source_taxonomy"]
        if str(taxonomy["asset_type"]) != "partnet":
            raise ValueError("当前最小验证适配器仅处理选定的 PartNet episode")
        name, index = partnet_object_name(self.episode)
        external["Envs"]["object_infos"].update(
            type="partnet",
            group=str(taxonomy["object_group"]),
            index=index,
            name=name,
            scale=1.0,
        )
        return external

    def _make_environment(self) -> None:
        external = self._external_config()
        cfg = parse_env_cfg(ARGS.task, device=ARGS.device, num_envs=1, use_fabric=True)
        cfg = update_env_cfg(cfg, external)
        cfg.room_id = room_index(self.episode, str(self.episode["source_taxonomy"]["object_group"]))
        cfg.record_split = str(self.episode["scene"]["room_infos"]["split"])
        terrain_path = self.output_dir / "local_empty_terrain.usda"
        terrain_path.write_text('#usda 1.0\n(\n    defaultPrim = "Terrain"\n)\n\ndef Xform "Terrain" {}\n')
        cfg.terrain.terrain_type = "usd"
        cfg.terrain.usd_path = str(terrain_path)
        # setup 阶段必须开启，环境才会创建正式房间和两路本体相机。
        cfg.record_trajectory = True
        cfg.record_episode = 1
        cfg.record_exist = 0
        cfg.vla_mode = True
        cfg.action_frame = "world"
        cfg.test_mode = True
        cfg.exit_flag = False
        cfg.log_dir = str(self.output_dir / "internal_recording")
        cfg.episode_length_s = 120.0
        for camera in (cfg.camera_head_cfg, cfg.camera_arm_cfg):
            camera.data_types = ["rgb"]
            camera.width = ARGS.camera_width
            camera.height = ARGS.camera_height
            camera.update_period = float(cfg.sim.dt * cfg.decimation)
        cfg.viewer.resolution = (ARGS.overview_width, ARGS.overview_height)
        Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
        self.env = gym.make(ARGS.task, cfg=cfg, render_mode="rgb_array")
        self.raw = self.env.unwrapped
        hand_name = str(self.schema["hand_joint_names"][0])
        self.reference_hand_index = int(self.raw._robot.find_joints(hand_name)[0][0])
        self.raw.cfg.record_trajectory = False
        self.env.reset()
        # 先完成一次标准环境 step，初始化 action/reward 中间缓存，再恢复数据集状态。
        zero = torch.zeros((1, 7), device=self.raw.device)
        self.env.step(zero)
        self._restore_dataset_state()
        current = self._state()
        eye = current.base_pose.copy()
        self.raw.sim.set_camera_view(
            eye=np.asarray([eye[0] + 1.6, eye[1] - 1.2, 1.55]),
            target=np.asarray([eye[0], eye[1] + 0.25, 0.90]),
        )
        self.raw.render()
        self.raw.sim.render()
        self.base_joint_target = self.raw._robot.data.joint_pos[0].detach().clone()

    def _restore_dataset_state(self) -> None:
        assert self.raw is not None
        robot = self.episode["init"]["robot"]
        obj = self.episode["init"]["object"]
        robot_root = robot["root_link_state_w"][0]
        object_root = obj["root_link_state_w"][0]
        if len(robot["joint_pos"][0]) != int(self.raw._robot.num_joints):
            raise RuntimeError("数据集与当前 G1 USD 的关节数量不一致")
        device = self.raw.device
        robot_joint_position = np.asarray(robot["joint_pos"], dtype=np.float32).copy()
        robot_joint_velocity = np.asarray(robot["joint_vel"], dtype=np.float32).copy()
        if ARGS.initial_state_source == "dataset_frame":
            frame_joint = np.asarray(
                self.reference_state["robot_joint"][self.initial_frame_index],
                dtype=np.float32,
            )
            if frame_joint.shape != (len(self.schema["joint_names"]), 3):
                raise RuntimeError(
                    "reference robot_joint 形状不符合 [joint_count,3]："
                    f"{frame_joint.shape}"
                )
            used_indices: set[int] = set()
            for source_index, joint_name in enumerate(self.schema["joint_names"]):
                matches = self.raw._robot.find_joints(str(joint_name))[0]
                if len(matches) != 1:
                    raise RuntimeError(
                        f"Isaac USD 中 joint {joint_name!r} 匹配数量为 {len(matches)}"
                    )
                target_index = int(matches[0])
                if target_index in used_indices:
                    raise RuntimeError(f"joint name 映射重复到 index {target_index}")
                used_indices.add(target_index)
                robot_joint_position[0, target_index] = frame_joint[source_index, 0]
                robot_joint_velocity[0, target_index] = frame_joint[source_index, 1]
            if len(used_indices) != int(self.raw._robot.num_joints):
                raise RuntimeError("frame 0 joint name 未覆盖当前 G1 USD 全部关节")
        self.expected_joint_position = robot_joint_position[0].astype(
            np.float64, copy=True
        )
        self.expected_joint_velocity = robot_joint_velocity[0].astype(
            np.float64, copy=True
        )
        self.raw._robot.write_root_pose_to_sim(
            torch.tensor([robot_root[:7]], dtype=torch.float32, device=device)
        )
        self.raw._robot.write_root_velocity_to_sim(
            torch.tensor([robot_root[7:13]], dtype=torch.float32, device=device)
        )
        self.raw._robot.write_joint_state_to_sim(
            torch.tensor(robot_joint_position, dtype=torch.float32, device=device),
            torch.tensor(robot_joint_velocity, dtype=torch.float32, device=device),
        )
        self.raw._object.write_root_pose_to_sim(
            torch.tensor([object_root[:7]], dtype=torch.float32, device=device)
        )
        self.raw._object.write_root_velocity_to_sim(
            torch.tensor([object_root[7:13]], dtype=torch.float32, device=device)
        )
        if hasattr(self.raw._object, "write_joint_state_to_sim"):
            self.raw._object.write_joint_state_to_sim(
                torch.tensor(obj["joint_pos"], dtype=torch.float32, device=device),
                torch.tensor(obj["joint_vel"], dtype=torch.float32, device=device),
            )

        # 房间 Xform 使用数据集记录的 reset 后世界位姿；这只发生在 episode 初始化。
        import omni.usd

        room = self.episode["init"]["room"]
        room_info = self.episode["scene"]["room_infos"]
        prim = omni.usd.get_context().get_stage().GetPrimAtPath("/World/Room")
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*[float(x) for x in room["room_pos"]]))
        xform.AddRotateXYZOp(UsdGeom.XformOp.PrecisionFloat).Set(
            Gf.Vec3f(*[float(x) for x in room["room_rot"]])
        )
        scale = float(room_info.get("scale", 1.0))
        xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Vec3d(scale, scale, scale)
        )
        self.raw.scene.write_data_to_sim()
        self.raw.sim.forward()
        self.raw.scene.update(dt=0.0)
        self.raw._compute_intermediate_values()
        # 写状态后同步 position target，防止下一次 camera warm-up 又被旧 target
        # 拉回 metadata reset pose。
        self.raw._robot.set_joint_position_target(
            torch.tensor(robot_joint_position, dtype=torch.float32, device=device)
        )
        if hasattr(self, "base_joint_target"):
            self.base_joint_target = self.raw._robot.data.joint_pos[0].detach().clone()

    def _state(self):
        from eval_utils.wam_g1_validation.contracts import RobotState

        raw = self.raw
        base_position = raw.robot_base_pos[0].detach().cpu().numpy()
        base_rotation = quaternion_to_matrix(raw.robot_base_rot[0].detach().cpu().numpy())
        eef_rotation = quaternion_to_matrix(raw.robot_hand_rot[0].detach().cpu().numpy())
        joint = raw._robot.data.joint_pos[0].detach().cpu().numpy()
        raw_lower = raw.robot_joint_lower_limits.detach().cpu().numpy().copy()
        raw_upper = raw.robot_joint_upper_limits.detach().cpu().numpy().copy()
        # 极少数 continuous joint 可能报告非有限 limit；控制契约使用保守有限替代。
        raw_lower = np.where(np.isfinite(raw_lower), raw_lower, joint - 2 * np.pi)
        raw_upper = np.where(np.isfinite(raw_upper), raw_upper, joint + 2 * np.pi)
        # G1 夹爪包含反向 mimic joint，USD 可能为它们报告 lower > upper。
        # 安全契约始终使用有序区间，但环境侧仍保留原始方向完成 hand 映射。
        lower = np.minimum(raw_lower, raw_upper)
        upper = np.maximum(raw_lower, raw_upper)
        upper = np.maximum(upper, lower + 1e-5)

        # 本适配器只主动控制 rotate-base、右臂和 hand。其余关节由原环境保持，
        # 不应因为数据集初始状态与 USD 被动关节 limit 的微小差异触发整机急停。
        active_indices = list(
            dict.fromkeys(
                [
                    int(index)
                    for index in (
                        list(raw.robot_arm_joint_indices)
                        + list(raw.robot_hand_joint_indices)
                    )
                ]
            )
        )
        passive = np.ones(joint.shape, dtype=bool)
        passive[np.asarray(active_indices, dtype=np.int64)] = False
        lower[passive] = joint[passive] - 2 * np.pi
        upper[passive] = joint[passive] + 2 * np.pi
        hand_index = getattr(self, "reference_hand_index", raw.robot_hand_joint_indices[0])
        return RobotState(
            tick=self.tick,
            sim_time=self.tick * float(raw.cfg.sim.dt * raw.cfg.decimation),
            base_pose=np.asarray(
                [base_position[0], base_position[1], math.atan2(base_rotation[1, 0], base_rotation[0, 0])]
            ),
            eef_position=raw.robot_hand_pos[0].detach().cpu().numpy(),
            eef_rotation=eef_rotation,
            joint_position=joint,
            joint_lower=lower,
            joint_upper=upper,
            base_height=float(base_position[2]),
            hand_position=float(joint[hand_index]),
            hand_lower=float(lower[hand_index]),
            hand_upper=float(upper[hand_index]),
        )

    def get_rgb(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            rgb_numpy(self.raw._camera_head.data.output["rgb"])[None],
            rgb_numpy(self.raw._camera_arm.data.output["rgb"])[None],
        )

    def restore_after_warmup(self) -> None:
        """相机 warm-up 后再次恢复 frame 0，确保第一条 WAM 请求不含漂移。"""
        self._restore_dataset_state()
        self.tick = 0
        self.raw.render()
        self.raw.sim.render()

    def _mounted_camera_pose(
        self,
        parent_body_name: str,
        offset_position: tuple[float, float, float],
        offset_quaternion: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        body_index = list(self.raw._robot.body_names).index(parent_body_name)
        parent_position = (
            self.raw._robot.data.body_link_pos_w[0, body_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        parent_quaternion = (
            self.raw._robot.data.body_link_quat_w[0, body_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        pure_offset = np.asarray([0.0, *offset_position], dtype=np.float64)
        conjugate = parent_quaternion * np.asarray([1.0, -1.0, -1.0, -1.0])
        rotated = multiply_quaternions(
            multiply_quaternions(parent_quaternion, pure_offset), conjugate
        )[1:]
        camera_quaternion = multiply_quaternions(
            parent_quaternion, np.asarray(offset_quaternion, dtype=np.float64)
        )
        camera_quaternion /= max(float(np.linalg.norm(camera_quaternion)), 1e-12)
        return parent_position + rotated, camera_quaternion

    def _dataset_video_frame(self, view: str) -> np.ndarray:
        info = read_json(ARGS.dataset_root.resolve() / "meta/info.json")
        chunk_size = int(info.get("chunks_size", info.get("chunk_size", 1000)))
        video_key = f"observation.images.{view}"
        path = ARGS.dataset_root.resolve() / str(info["video_path"]).format(
            episode_chunk=ARGS.episode_index // chunk_size,
            episode_index=ARGS.episode_index,
            video_key=video_key,
        )
        capture = cv2.VideoCapture(str(path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, self.initial_frame_index)
        ok, bgr = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"无法读取训练视频 frame {self.initial_frame_index}: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def initial_state_report(self) -> dict[str, Any]:
        """回读 PhysX/FK/相机状态，并与训练 frame 做硬阈值验收。"""
        frame = self.initial_frame_index
        expected_base = np.asarray(self.reference_state["robot_base"][frame], dtype=np.float64)
        expected_eef = np.asarray(self.reference_state["robot_hand"][frame], dtype=np.float64)
        expected_head = np.asarray(
            self.reference_state["camera_head_pose"][frame], dtype=np.float64
        )
        expected_wrist = np.asarray(
            self.reference_state["camera_arm_pose"][frame], dtype=np.float64
        )
        current = self._state()
        actual_joint = self.raw._robot.data.joint_pos[0].detach().cpu().numpy()
        head_position, head_quaternion = self._mounted_camera_pose(
            "head_link2", (0.1, 0.0, 0.0), (0.7071, 0.7071, 0.0, 0.0)
        )
        wrist_position, wrist_quaternion = self._mounted_camera_pose(
            "gripper_r_base_link",
            (0.0, 0.05, 0.05),
            (0.7071, 0.0, -0.7071, 0.0),
        )
        # 参考相机 pose 使用 xyz+rpy。
        def rpy_quaternion(pose: np.ndarray) -> np.ndarray:
            roll, pitch, yaw = pose[3:6]
            cr, sr = np.cos(roll / 2.0), np.sin(roll / 2.0)
            cp, sp = np.cos(pitch / 2.0), np.sin(pitch / 2.0)
            cy, sy = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
            return np.asarray(
                [
                    cr * cp * cy + sr * sp * sy,
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy,
                ]
            )

        joint_error = np.abs(actual_joint - self.expected_joint_position)
        active_indices = np.asarray(
            list(
                dict.fromkeys(
                    list(self.raw.robot_arm_joint_indices)
                    + list(self.raw.robot_hand_joint_indices)
                )
            ),
            dtype=np.int64,
        )
        eef_rotation_expected = quaternion_to_matrix(rpy_quaternion(expected_eef))
        metrics = {
            "base_xy_error_m": float(
                np.linalg.norm(current.base_pose[:2] - expected_base[:2])
            ),
            "base_yaw_error_deg": float(
                np.degrees(
                    abs(
                        (current.base_pose[2] - expected_base[5] + np.pi)
                        % (2.0 * np.pi)
                        - np.pi
                    )
                )
            ),
            "eef_position_error_m": float(
                np.linalg.norm(current.eef_position - expected_eef[:3])
            ),
            "eef_rotation_error_deg": quaternion_angle_degrees(
                matrix_to_quaternion(current.eef_rotation),
                matrix_to_quaternion(eef_rotation_expected),
            ),
            "joint_max_abs_error_rad": float(joint_error.max()),
            "active_joint_max_abs_error_rad": float(joint_error[active_indices].max()),
            "hand_joint_max_abs_error_rad": float(
                joint_error[np.asarray(self.raw.robot_hand_joint_indices, dtype=np.int64)].max()
            ),
            "head_camera_position_error_m": float(
                np.linalg.norm(head_position - expected_head[:3])
            ),
            "head_camera_rotation_error_deg": quaternion_angle_degrees(
                head_quaternion, rpy_quaternion(expected_head)
            ),
            "wrist_camera_position_error_m": float(
                np.linalg.norm(wrist_position - expected_wrist[:3])
            ),
            "wrist_camera_rotation_error_deg": quaternion_angle_degrees(
                wrist_quaternion, rpy_quaternion(expected_wrist)
            ),
        }
        simulated_head, simulated_wrist = self.get_rgb()
        image_metrics = {}
        for view, simulated in (
            ("head", simulated_head[0]),
            ("wrist", simulated_wrist[0]),
        ):
            reference = self._dataset_video_frame(view)
            if reference.shape != simulated.shape:
                reference = cv2.resize(reference, (simulated.shape[1], simulated.shape[0]))
            difference = simulated.astype(np.float64) - reference.astype(np.float64)
            mse = float(np.mean(np.square(difference)))
            image_metrics[view] = {
                "mae_uint8": float(np.mean(np.abs(difference))),
                "psnr_db": float(20.0 * np.log10(255.0 / max(np.sqrt(mse), 1e-12))),
            }
            comparison = np.hstack([reference, simulated])
            cv2.imwrite(
                str(self.output_dir / f"frame0_{view}_reference_vs_sim.png"),
                cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR),
            )
        thresholds = {
            "base_xy_error_m": 0.002,
            "base_yaw_error_deg": 0.2,
            "eef_position_error_m": 0.005,
            "eef_rotation_error_deg": 0.5,
            "active_joint_max_abs_error_rad": 0.01,
            "hand_joint_max_abs_error_rad": 0.01,
            "head_camera_position_error_m": 0.002,
            "head_camera_rotation_error_deg": 0.2,
            "wrist_camera_position_error_m": 0.002,
            "wrist_camera_rotation_error_deg": 0.2,
        }
        checks = {
            key: bool(metrics[key] <= threshold)
            for key, threshold in thresholds.items()
        }
        return {
            "source": ARGS.initial_state_source,
            "frame_index": frame,
            "metrics": metrics,
            "thresholds": thresholds,
            "checks": checks,
            "passed": bool(all(checks.values())),
            "image_metrics": image_metrics,
        }

    def state_condition(self) -> np.ndarray:
        state = self._state()
        from eval_utils.wam_g1_validation.geometry import pose_world_to_base

        position_base, rotation_base = pose_world_to_base(
            state.base_pose, state.eef_position, state.eef_rotation, state.base_height
        )
        # 训练 observation.state 是当前 EEF 相对当前 Base 的 xyz+rpy，而不是世界 pose。
        return np.concatenate([position_base, matrix_to_rpy(rotation_base)]).astype(np.float32)

    def _arm_target(self, position: np.ndarray, rotation: np.ndarray) -> torch.Tensor:
        raw = self.raw
        arm_indices = raw.robot_arm_joint_indices[2:]
        position_tensor = torch.as_tensor(position, dtype=torch.float32, device=raw.device).view(1, 3)
        quaternion_tensor = torch.as_tensor(
            matrix_to_quaternion(rotation), dtype=torch.float32, device=raw.device
        ).view(1, 4)
        target_position_root, target_rotation_root = subtract_frame_transforms(
            raw.robot_root_pos,
            raw.robot_root_rot,
            position_tensor,
            quaternion_tensor,
        )
        current_position_root, current_rotation_root = subtract_frame_transforms(
            raw.robot_root_pos,
            raw.robot_root_rot,
            raw.robot_hand_pos,
            raw.robot_hand_rot,
        )
        jacobian = raw._robot.root_physx_view.get_jacobians()[
            :, raw.robot_hand_body_index - 1, :, arm_indices
        ]
        raw.diff_ik_controller.set_command(
            torch.cat([target_position_root, target_rotation_root], dim=-1)
        )
        return raw.diff_ik_controller.compute(
            current_position_root,
            current_rotation_root,
            jacobian,
            raw._robot.data.joint_pos[:, arm_indices],
        )

    def _record(self, label: str, extra: dict[str, Any] | None = None) -> None:
        self.raw.sim.render()
        self.video.add(
            self.raw.render(),
            self.raw._camera_head.data.output["rgb"],
            self.raw._camera_arm.data.output["rgb"],
            label,
        )
        row = {"frame": self.video.frames, "tick": self.tick, "label": label}
        if extra:
            row.update(extra)
        self.video_rows.append(row)

    def hold(self, ticks: int, label: str, *, record: bool = True) -> None:
        for _ in range(ticks):
            current = self._state()
            from eval_utils.wam_g1_validation.contracts import ControlCommand

            command = ControlCommand(
                base_forward_velocity=0.0,
                base_yaw_velocity=0.0,
                eef_position_target=current.eef_position,
                eef_rotation_target=current.eef_rotation,
                hand_target=current.hand_position,
                joint_lower=current.joint_lower,
                joint_upper=current.joint_upper,
                emergency_stop=True,
                reason=label,
            )
            self.step(command)
            if record:
                self._record(label)

    def step(self, command):
        raw = self.raw
        state_before = self._state()
        target = raw._robot.data.joint_pos.detach().clone()
        base_indices = raw.robot_arm_joint_indices[:2]
        arm_indices = raw.robot_arm_joint_indices[2:]
        dt = float(raw.cfg.sim.dt * raw.cfg.decimation)
        smooth_lead = ARGS.controller_mode == "smooth"
        yaw_lead = ARGS.base_yaw_actuator_lead if smooth_lead else 1.0
        forward_lead = ARGS.base_forward_actuator_lead if smooth_lead else 1.0
        # rotate_base 的前两个执行器依次为 yaw(revolute) 和 forward(prismatic)。
        # 每个 tick 都从实测关节位置生成下一步 position target。旧实现持续在历史
        # target 上累加；当 actuator 跟踪存在延迟时，同一 pose error 会反复积分，
        # 导致 target windup 和明显的 Base 过冲/抖动。
        measured_joint = raw._robot.data.joint_pos[0]
        self.base_joint_target[base_indices[0]] = (
            measured_joint[base_indices[0]]
            + float(command.base_yaw_velocity) * dt * yaw_lead
        )
        self.base_joint_target[base_indices[1]] = (
            measured_joint[base_indices[1]]
            + float(command.base_forward_velocity) * dt * forward_lead
        )
        target[:, base_indices] = self.base_joint_target[base_indices].view(1, -1)

        ik_failure = False
        actuator_eef_position_target = np.asarray(
            command.eef_position_target, dtype=np.float64
        ).copy()
        actuator_eef_rotation_target = np.asarray(
            command.eef_rotation_target, dtype=np.float64
        ).copy()
        if not command.emergency_stop:
            if smooth_lead:
                actuator_eef_position_target = state_before.eef_position + (
                    ARGS.eef_position_actuator_lead
                    * (actuator_eef_position_target - state_before.eef_position)
                )
                actuator_eef_rotation_target = extrapolate_rotation(
                    state_before.eef_rotation,
                    actuator_eef_rotation_target,
                    ARGS.eef_rotation_actuator_lead,
                )
            arm = self._arm_target(
                actuator_eef_position_target, actuator_eef_rotation_target
            )
            if torch.isfinite(arm).all():
                target[:, arm_indices] = arm
            else:
                ik_failure = True

        hand_indices = raw.robot_hand_joint_indices
        if not command.emergency_stop:
            ref = self.reference_hand_index
            ref_lower = float(raw.robot_joint_lower_limits[ref])
            ref_upper = float(raw.robot_joint_upper_limits[ref])
            hand_fraction = float(
                (command.hand_target - ref_lower) / max(ref_upper - ref_lower, 1e-6)
            )
            if ARGS.safety_mode == "strict":
                hand_fraction = float(np.clip(hand_fraction, 0.0, 1.0))
            hand_lower = raw.robot_joint_lower_limits[hand_indices]
            hand_upper = raw.robot_joint_upper_limits[hand_indices]
            target[:, hand_indices] = hand_lower + hand_fraction * (hand_upper - hand_lower)
        lower = torch.as_tensor(command.joint_lower, dtype=torch.float32, device=raw.device)
        upper = torch.as_tensor(command.joint_upper, dtype=torch.float32, device=raw.device)
        unclamped = target.clone()
        # 只 clamp 实际受本控制器驱动的 Base/右臂/hand；其余关节保持当前状态，
        # 避免“joint-limit margin”把本来位于下限的左臂/躯干误推离初始位姿。
        active_indices = list(dict.fromkeys(base_indices + arm_indices + hand_indices))
        active = torch.as_tensor(active_indices, dtype=torch.long, device=raw.device)
        if ARGS.safety_mode == "strict":
            target[:, active] = torch.maximum(
                torch.minimum(target[:, active], upper[active].view(1, -1)),
                lower[active].view(1, -1),
            )
            joint_clamped = bool(
                torch.any(torch.abs(target[:, active] - unclamped[:, active]) > 1e-7).item()
            )
        else:
            joint_clamped = False
        raw._robot.set_joint_position_target(target)
        for substep in range(int(raw.cfg.decimation)):
            raw._sim_step_counter += 1
            raw.scene.write_data_to_sim()
            raw.sim.step(render=False)
            if substep == int(raw.cfg.decimation) - 1:
                raw.sim.render()
            raw.scene.update(dt=float(raw.cfg.sim.dt))
        raw._compute_intermediate_values()
        raw._get_rewards()
        self.tick += 1
        state_after = self._state()
        info = {
            "task_success": bool(raw.env_success_flag[0].item() > 0.5),
            "success_now": bool(raw.env_success[0].item() > 0.5),
            "success_ratio": float(raw.env_success_ratio[0].item()),
            "ik_failure": ik_failure,
            "joint_limit_clamped": joint_clamped,
            "collision": False,
            "terminated": False,
            "truncated": False,
            "base_motion_m": float(
                np.linalg.norm(state_after.base_pose[:2] - state_before.base_pose[:2])
            ),
            "eef_motion_m": float(
                np.linalg.norm(state_after.eef_position - state_before.eef_position)
            ),
            "actuator_target": {
                "base_yaw_joint_position": float(
                    self.base_joint_target[base_indices[0]].item()
                ),
                "base_forward_joint_position": float(
                    self.base_joint_target[base_indices[1]].item()
                ),
                "eef_position_world": actuator_eef_position_target,
                "eef_rotation_world": actuator_eef_rotation_target,
                "base_yaw_lead": yaw_lead,
                "base_forward_lead": forward_lead,
                "eef_position_lead": (
                    ARGS.eef_position_actuator_lead if smooth_lead else 1.0
                ),
                "eef_rotation_lead": (
                    ARGS.eef_rotation_actuator_lead if smooth_lead else 1.0
                ),
            },
        }
        return state_after, info

    def reset(self):
        self.tick = 0
        return self._state()

    def close(self) -> None:
        self.video.close()
        save_json(self.output_dir / "video_timeline.json", self.video_rows)
        if self.env is not None:
            self.env.close()


def make_mock_client():
    from eval_utils.wam_g1_validation.clients import CallableWamClient
    from eval_utils.wam_g1_validation.contracts import WamPlan
    from eval_utils.wam_g1_validation.geometry import matrix_to_rotation6d_rows, yaw_matrix

    def infer(request):
        offsets = np.asarray([1, 2, 4, 8, 16, 32, 48], dtype=np.int64)
        base = np.zeros((7, 4), dtype=np.float64)
        base[:, 0] = np.linspace(0.002, 0.048, 7)
        base[:, 3] = 1.0
        anchor_rotation = yaw_matrix(float(request.anchor_base_pose[2]))
        anchor_origin = np.asarray(
            [
                request.anchor_base_pose[0],
                request.anchor_base_pose[1],
                request.anchor_base_height,
            ]
        )
        eef_anchor = (request.anchor_eef_position - anchor_origin) @ anchor_rotation
        rotation_anchor = anchor_rotation.T @ request.anchor_eef_rotation
        manipulator = np.zeros((7, 21), dtype=np.float64)
        manipulator[:, :3] = eef_anchor + np.linspace(0.001, 0.012, 7)[:, None] * np.asarray(
            [1.0, 0.0, 0.4]
        )
        manipulator[:, 3:9] = matrix_to_rotation6d_rows(rotation_anchor)
        manipulator[:, 9] = float(request.state_condition[-1] * 0.0 + 0.5)
        return WamPlan(
            request_id=request.request_id,
            episode_id=request.episode_id,
            anchor_tick=request.anchor_tick,
            anchor_sim_time=request.anchor_sim_time,
            arrival_sim_time=request.anchor_sim_time,
            target_tick_offsets=offsets,
            base_plan=base,
            manipulator_plan=manipulator,
            output_space="physical",
            inference_latency_s=0.0,
            block_anchor_offsets=np.asarray([0, 48, 96, 144]),
            prediction_horizon_ticks=48,
            execution_horizon_ticks=16,
            executable_waypoint_indices=np.asarray([0, 1, 2, 3, 4]),
        )

    return CallableWamClient(infer)


def main() -> int:
    output_dir = ARGS.output_dir.expanduser().resolve() / f"episode_{ARGS.episode_index:06d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "running",
        "mode": "stop_and_plan",
        "episode_index": ARGS.episode_index,
        "wam_backend": ARGS.wam_backend,
        "errors": [],
    }
    save_json(output_dir / "minival_report.json", report)
    adapter = None
    try:
        dreamzero_root = ARGS.dreamzero_root.expanduser().resolve()
        if str(dreamzero_root) not in sys.path:
            sys.path.insert(0, str(dreamzero_root))
        from eval_utils.wam_g1_validation.clients import WebsocketWamClient
        from eval_utils.wam_g1_validation.contracts import CameraContract, PlanRequest, SafetyConfig
        from eval_utils.wam_g1_validation.runtime import ActivePlanExecutor, SafetySupervisor

        dataset_root = ARGS.dataset_root.expanduser().resolve()
        io_contract = load_dataset_io_contract(dataset_root, ARGS.plan_stats)
        expected_camera = io_contract["camera"]
        if (ARGS.camera_width, ARGS.camera_height) != (
            expected_camera["width"],
            expected_camera["height"],
        ):
            raise ValueError(
                "Isaac 原始相机必须与训练数据采集分辨率一致，实际为 "
                f"{ARGS.camera_width}x{ARGS.camera_height}，期望为 "
                f"{expected_camera['width']}x{expected_camera['height']}"
            )
        episode, instruction = read_episode(dataset_root, ARGS.episode_index)
        reference_state, reference_path = load_reference_state(
            dataset_root, ARGS.episode_index
        )
        report["reference_state"] = str(reference_path)
        adapter = IsaacG1Adapter(
            episode,
            instruction,
            output_dir,
            reference_state,
            ARGS.initial_frame_index,
        )
        raw_control_fps = 1.0 / float(adapter.raw.cfg.sim.dt * adapter.raw.cfg.decimation)
        if not math.isclose(
            raw_control_fps, float(io_contract["time"]["control_fps"]), abs_tol=1e-8
        ):
            raise ValueError(
                f"Isaac control_fps={raw_control_fps} 与训练数据 "
                f"{io_contract['time']['control_fps']} 不一致"
            )
        camera = CameraContract(
            width=ARGS.camera_width,
            height=ARGS.camera_height,
            control_fps=float(io_contract["time"]["control_fps"]),
        )
        safety = SafetyConfig(
            mode=ARGS.safety_mode,
            controller_mode=ARGS.controller_mode,
            execute_ticks=ARGS.execute_ticks,
            max_base_linear_mps=ARGS.max_base_linear_mps,
            max_base_yaw_rps=ARGS.max_base_yaw_rps,
            max_base_linear_accel_mps2=ARGS.max_base_linear_accel_mps2,
            max_base_yaw_accel_rps2=ARGS.max_base_yaw_accel_rps2,
            base_lateral_gain_rps_per_m=ARGS.base_lateral_gain_rps_per_m,
            max_base_lateral_correction_rps=ARGS.max_base_lateral_correction_rps,
            max_eef_linear_mps=ARGS.max_eef_linear_mps,
            max_eef_angular_rps=ARGS.max_eef_angular_rps,
            max_eef_linear_accel_mps2=ARGS.max_eef_linear_accel_mps2,
            max_eef_angular_accel_rps2=ARGS.max_eef_angular_accel_rps2,
            base_position_gain_s_inv=ARGS.base_position_gain_s_inv,
            base_yaw_gain_s_inv=ARGS.base_yaw_gain_s_inv,
            eef_position_gain_s_inv=ARGS.eef_position_gain_s_inv,
            eef_rotation_gain_s_inv=ARGS.eef_rotation_gain_s_inv,
            # stop-and-plan 不推进 sim time；网络 wall latency 单独记录。
            plan_timeout_s=1.0,
        )
        if ARGS.wam_backend == "websocket":
            client = WebsocketWamClient(ARGS.wam_host, ARGS.wam_port)
        elif ARGS.wam_backend == "gt":
            from eval_utils.wam_g1_validation.gt_oracle import GtTrajectoryClient

            schema = read_json(dataset_root / "meta/robot_schema.json")
            gt_state_infos = (
                ARGS.gt_state_infos.expanduser().resolve()
                if ARGS.gt_state_infos is not None
                else dataset_root
                / "reference"
                / f"episode_{ARGS.episode_index:06d}"
                / "state_infos.pkl"
            )
            gt_kwargs = {
                "hand_joint_index": int(schema["hand_joint_indices"][0]),
                "target_tick_offsets": np.asarray(
                    io_contract["plan"]["offsets"], dtype=np.int64
                ),
                "plan_stride": ARGS.execute_ticks,
                "start_frame": ARGS.gt_start_frame,
            }
            if gt_state_infos.is_file():
                client = GtTrajectoryClient.from_state_infos(
                    gt_state_infos, **gt_kwargs
                )
            else:
                client = GtTrajectoryClient(
                    robot_base=reference_state["robot_base"],
                    robot_hand=reference_state["robot_hand"],
                    robot_joint=reference_state["robot_joint"],
                    **gt_kwargs,
                )
            report["gt_oracle"] = {
                "state_infos": str(gt_state_infos),
                "start_frame": ARGS.gt_start_frame,
                "plan_stride": ARGS.execute_ticks,
                "world_reference_reencoded_to_actual_anchor": True,
            }
        else:
            client = make_mock_client()
        client.reset(ARGS.episode_index)
        supervisor = SafetySupervisor(safety)
        if safety.unrestricted:
            print(
                "[WAM G1 MINIVAL] WARNING: unrestricted 模式已启用；"
                "模型输出不会经过训练动态、速度、workspace 或软件 joint-limit 门禁。",
                flush=True,
            )
        current = adapter.reset()
        adapter.hold(ARGS.warmup_ticks, "Camera warmup hold", record=False)
        adapter.restore_after_warmup()
        current = adapter._state()
        initial = current
        initial_state_report = adapter.initial_state_report()
        save_json(output_dir / "initial_state_restore_report.json", initial_state_report)
        report["initial_state_restore"] = initial_state_report
        save_json(output_dir / "minival_report.json", report)
        if (
            ARGS.initial_state_source == "dataset_frame"
            and not initial_state_report["passed"]
        ):
            message = (
                "训练 frame 0 恢复未通过验收；详见 initial_state_restore_report.json"
            )
            if ARGS.initial_state_validation == "strict":
                raise RuntimeError(message)
            print(f"[WAM G1 MINIVAL] WARNING: {message}", flush=True)
        head_probe, wrist_probe = adapter.get_rgb()
        camera.validate_clip(head_probe, "head_rgb")
        camera.validate_clip(wrist_probe, "wrist_rgb")
        state_probe = adapter.state_condition()
        # 请求批次中的 RGB、状态、时间戳严格一一对应。第一次只提交当前 anchor；
        # 后续批次只提交上一计划执行期间到达的 16 条真实观测。
        head_history = [head_probe.copy()]
        wrist_history = [wrist_probe.copy()]
        state_history = [state_probe.copy()]
        timestamp_history = [float(current.sim_time)]
        state_q01 = np.asarray(io_contract["state"]["q01"], dtype=np.float32)
        state_q99 = np.asarray(io_contract["state"]["q99"], dtype=np.float32)
        state_normalized = np.clip(
            2.0 * (state_probe - state_q01) / (state_q99 - state_q01) - 1.0,
            -1.0,
            1.0,
        )
        io_contract["runtime"] = {
            "head_shape": list(head_probe.shape),
            "wrist_shape": list(wrist_probe.shape),
            "state_base_relative": state_probe,
            "state_normalized": state_normalized,
            "state_clipped_dimensions": np.flatnonzero(
                (state_probe < state_q01) | (state_probe > state_q99)
            ),
            "physics_fps": 1.0 / float(adapter.raw.cfg.sim.dt),
            "control_fps": raw_control_fps,
            "camera_spawn": {
                "head_focal_length": float(adapter.raw.cfg.camera_head_cfg.spawn.focal_length),
                "head_horizontal_aperture": float(
                    adapter.raw.cfg.camera_head_cfg.spawn.horizontal_aperture
                ),
                "wrist_focal_length": float(adapter.raw.cfg.camera_arm_cfg.spawn.focal_length),
                "wrist_horizontal_aperture": float(
                    adapter.raw.cfg.camera_arm_cfg.spawn.horizontal_aperture
                ),
            },
        }
        camera_spawn = io_contract["runtime"]["camera_spawn"]
        if not all(
            math.isclose(value, expected, abs_tol=1e-8)
            for value, expected in (
                (camera_spawn["head_focal_length"], expected_camera["focal_length"]),
                (
                    camera_spawn["head_horizontal_aperture"],
                    expected_camera["horizontal_aperture"],
                ),
                (camera_spawn["wrist_focal_length"], expected_camera["focal_length"]),
                (
                    camera_spawn["wrist_horizontal_aperture"],
                    expected_camera["horizontal_aperture"],
                ),
            )
        ):
            raise ValueError("Isaac 相机内参与训练数据采集契约不一致")
        save_json(output_dir / "io_contract_report.json", io_contract)
        plan_rows = []
        control_rows = []
        request_id = ARGS.episode_index * 1000
        task_success = False
        rejected_plan_reasons: list[str] = []

        for plan_index in range(ARGS.max_plans):
            expected_observations = 1 if plan_index == 0 else ARGS.execute_ticks
            head = np.concatenate(head_history, axis=0)
            wrist = np.concatenate(wrist_history, axis=0)
            states = np.stack(state_history, axis=0)
            timestamps = np.asarray(timestamp_history, dtype=np.float64)
            actual_counts = (head.shape[0], wrist.shape[0], states.shape[0], timestamps.size)
            if actual_counts != (expected_observations,) * 4:
                raise RuntimeError(
                    f"v2 request {plan_index} 期望 {expected_observations} 条新观测，"
                    f"RGB/state/time 实际为 {actual_counts}"
                )
            if not np.isclose(timestamps[-1], current.sim_time, atol=1e-8, rtol=0.0):
                raise RuntimeError("请求最后一条观测时间与当前仿真 anchor 不一致")
            request_id += 1
            request = PlanRequest(
                request_id=request_id,
                episode_id=ARGS.episode_index,
                anchor_tick=current.tick,
                anchor_sim_time=current.sim_time,
                instruction=instruction,
                head_rgb=head,
                wrist_rgb=wrist,
                state_condition=states[-1],
                state_history=states,
                timestamps=timestamps,
                anchor_base_pose=current.base_pose,
                anchor_base_height=current.base_height,
                anchor_eef_position=current.eef_position,
                anchor_eef_rotation=current.eef_rotation,
                camera=camera,
            )
            started = time.perf_counter()
            plan = client.infer(request)
            wall_latency = time.perf_counter() - started
            expected_offsets = np.asarray(
                io_contract["plan"]["offsets"], dtype=np.int64
            )
            actual_offsets = np.asarray(plan.target_tick_offsets, dtype=np.int64)
            offsets_match = bool(np.array_equal(actual_offsets, expected_offsets))
            io_contract["checks"][
                "runtime_plan_offsets_match_selected_stats"
            ] = offsets_match
            io_contract["runtime"]["plan_offsets"] = actual_offsets
            if not offsets_match:
                raise ValueError(
                    "WAM 返回 offsets 与 checkpoint 计划统计不一致: "
                    f"actual={actual_offsets.tolist()} "
                    f"expected={expected_offsets.tolist()}"
                )
            expected_anchors = io_contract["plan"].get("block_anchor_offsets")
            if ARGS.wam_backend == "websocket" and expected_anchors is not None:
                actual_anchors = np.asarray(plan.block_anchor_offsets, dtype=np.int64)
                anchors_match = bool(
                    np.array_equal(
                        actual_anchors,
                        np.asarray(expected_anchors, dtype=np.int64),
                    )
                )
                io_contract["checks"][
                    "runtime_block_anchors_match_selected_stats"
                ] = anchors_match
                io_contract["runtime"]["block_anchor_offsets"] = actual_anchors
                if not anchors_match:
                    raise ValueError(
                        "WAM 返回 block anchors 与 checkpoint 计划统计不一致: "
                        f"actual={actual_anchors.tolist()} expected={expected_anchors}"
                    )
            save_json(output_dir / "io_contract_report.json", io_contract)
            if ARGS.wam_backend == "websocket":
                diagnostics = plan.io_diagnostics or {}
                reported_sequence = int(diagnostics.get("request_sequence_index", -1))
                reported_observations = int(
                    diagnostics.get("input_observation_count", -1)
                )
                cache_from_real = bool(
                    diagnostics.get("cache_rebuilt_from_real_history", False)
                )
                predicted_rgb_persisted = bool(
                    diagnostics.get("predicted_rgb_persisted", True)
                )
                latest_server_time = float(
                    diagnostics.get("buffer_latest_sim_time", np.nan)
                )
                if (
                    reported_sequence != plan_index
                    or reported_observations != expected_observations
                    or not cache_from_real
                    or predicted_rgb_persisted
                    or not np.isclose(
                        latest_server_time,
                        request.anchor_sim_time,
                        atol=1e-8,
                        rtol=0.0,
                    )
                ):
                    raise RuntimeError(
                        "WAM/Isaac v2 真实历史时序不同步: "
                        f"client sequence/count/time={plan_index}/"
                        f"{expected_observations}/{request.anchor_sim_time:.9f}, "
                        f"server={reported_sequence}/{reported_observations}/"
                        f"{latest_server_time:.9f}, real_cache={cache_from_real}, "
                        f"predicted_rgb_persisted={predicted_rgb_persisted}"
                    )
                if plan.prediction_horizon_ticks != 48:
                    raise RuntimeError(
                        "WAM v2 prediction horizon 必须为 48 tick，实际为 "
                        f"{plan.prediction_horizon_ticks}"
                    )
                if plan.execution_horizon_ticks != ARGS.execute_ticks:
                    raise RuntimeError(
                        "WAM/Isaac execution horizon 不一致: "
                        f"server={plan.execution_horizon_ticks}, "
                        f"client={ARGS.execute_ticks}"
                    )
                expected_executable = np.flatnonzero(
                    actual_offsets <= ARGS.execute_ticks
                )
                if not np.array_equal(
                    np.asarray(plan.executable_waypoint_indices, dtype=np.int64),
                    expected_executable,
                ):
                    raise RuntimeError("WAM 返回的 executable waypoint 集合不正确")
            # 推理已经消费完当前批次；从下一次真实 control step 开始积累新批次。
            head_history = []
            wrist_history = []
            state_history = []
            timestamp_history = []
            executor = ActivePlanExecutor(safety)
            accepted = executor.accept(plan, request, current)
            plan_rows.append(
                {
                    "plan_index": plan_index,
                    "request_id": request_id,
                    "anchor_tick": request.anchor_tick,
                    "wall_latency_s": wall_latency,
                    "reported_latency_s": plan.inference_latency_s,
                    "accepted": accepted,
                    "rejected_reasons": list(executor.rejected),
                    "offsets": plan.target_tick_offsets,
                    "base_plan": plan.base_plan,
                    "manipulator_plan": plan.manipulator_plan,
                    "plan_geometry_before_projection": {
                        "base_yaw_vector_norm": plan.base_yaw_vector_norm,
                        "eef_rotation6d_row_norm": plan.eef_rotation6d_row_norm,
                        "eef_rotation6d_abs_cos": plan.eef_rotation6d_abs_cos,
                    },
                    "wam_io_diagnostics": plan.io_diagnostics,
                }
            )
            if not accepted:
                rejected_plan_reasons.extend(executor.rejected)
                # 质量门控失败时保持当前位置并保留全部诊断，不把坏计划送给 actuator。
                adapter.hold(1, "Rejected unsafe WAM plan")
                break

            for execution_index in range(ARGS.execute_ticks):
                targets, mode = executor.sample(current)
                if targets is None:
                    command = supervisor.stop(current, mode)
                    flags = {"stop": True, "reason": mode}
                else:
                    command, flags = supervisor.compute(
                        current, targets, executor.last_feedforward
                    )
                next_state, info = adapter.step(command)
                source_label = "GT oracle" if ARGS.wam_backend == "gt" else "WAM v2"
                adapter._record(
                    f"{source_label} | plan {plan_index + 1}/{ARGS.max_plans} | "
                    f"tick {execution_index + 1}/{ARGS.execute_ticks}",
                    {"request_id": request_id, "wall_latency_s": wall_latency},
                )
                control_rows.append(
                    {
                        "tick": current.tick,
                        "request_id": request_id,
                        "mode": mode,
                        "raw_wam_target": target_record(executor.last_raw_target),
                        "trajectory_target": target_record(
                            executor.last_trajectory_target
                        ),
                        "trajectory_feedforward": executor.last_feedforward,
                        "filtered_controller_target": {
                            "base_forward_velocity": command.base_forward_velocity,
                            "base_yaw_velocity": command.base_yaw_velocity,
                            "eef_position_world": command.eef_position_target,
                            "eef_rotation_world": command.eef_rotation_target,
                            "hand_target": command.hand_target,
                        },
                        "command": command,
                        "safety_flags": flags,
                        "info": info,
                        "state_before": current,
                        "state_after": next_state,
                    }
                )
                current = next_state
                arrived_head, arrived_wrist = adapter.get_rgb()
                head_history.append(arrived_head.copy())
                wrist_history.append(arrived_wrist.copy())
                state_history.append(adapter.state_condition().copy())
                timestamp_history.append(float(current.sim_time))
                task_success = bool(info["task_success"])
                if task_success:
                    break
            if task_success:
                break

        adapter.hold(ARGS.post_hold_ticks, "Post-run hold")
        final_state = adapter._state()
        save_json(output_dir / "plans.json", plan_rows)
        save_json(output_dir / "control_ticks.json", control_rows)
        run_status = "safety_rejected" if rejected_plan_reasons else "passed"
        report.update(
            status=run_status,
            checkpoint_control_executed=ARGS.wam_backend == "websocket" and bool(control_rows),
            gt_oracle_control_executed=ARGS.wam_backend == "gt" and bool(control_rows),
            closed_loop_eligible=not rejected_plan_reasons,
            rejected_plan_reasons=rejected_plan_reasons,
            task_success=task_success,
            instruction=instruction,
            plan_count=len(plan_rows),
            control_tick_count=len(control_rows),
            simulation={
                "physics_hz": 1.0 / float(adapter.raw.cfg.sim.dt),
                "control_hz": 1.0
                / float(adapter.raw.cfg.sim.dt * adapter.raw.cfg.decimation),
                "root_teleport_during_control": False,
                "initial_state_restore_only": True,
            },
            safety={
                "mode": ARGS.safety_mode,
                "controller_mode": ARGS.controller_mode,
                "software_output_gate_enabled": not safety.unrestricted,
                "software_motion_clamp_enabled": (
                    ARGS.controller_mode == "smooth" or not safety.unrestricted
                ),
                "execute_ticks": ARGS.execute_ticks,
                "v2_receding_real_history": True,
                "prediction_horizon_ticks": 48,
                "max_base_linear_mps": ARGS.max_base_linear_mps,
                "max_base_yaw_rps": ARGS.max_base_yaw_rps,
                "max_base_linear_accel_mps2": ARGS.max_base_linear_accel_mps2,
                "max_base_yaw_accel_rps2": ARGS.max_base_yaw_accel_rps2,
                "base_lateral_gain_rps_per_m": ARGS.base_lateral_gain_rps_per_m,
                "max_base_lateral_correction_rps": ARGS.max_base_lateral_correction_rps,
                "max_eef_linear_mps": ARGS.max_eef_linear_mps,
                "max_eef_angular_rps": ARGS.max_eef_angular_rps,
                "max_eef_linear_accel_mps2": ARGS.max_eef_linear_accel_mps2,
                "max_eef_angular_accel_rps2": ARGS.max_eef_angular_accel_rps2,
                "base_position_gain_s_inv": ARGS.base_position_gain_s_inv,
                "base_yaw_gain_s_inv": ARGS.base_yaw_gain_s_inv,
                "eef_position_gain_s_inv": ARGS.eef_position_gain_s_inv,
                "eef_rotation_gain_s_inv": ARGS.eef_rotation_gain_s_inv,
                "base_forward_actuator_lead": ARGS.base_forward_actuator_lead,
                "base_yaw_actuator_lead": ARGS.base_yaw_actuator_lead,
                "eef_position_actuator_lead": ARGS.eef_position_actuator_lead,
                "eef_rotation_actuator_lead": ARGS.eef_rotation_actuator_lead,
            },
            motion={
                "base_translation_m": float(
                    np.linalg.norm(final_state.base_pose[:2] - initial.base_pose[:2])
                ),
                "eef_translation_m": float(
                    np.linalg.norm(final_state.eef_position - initial.eef_position)
                ),
            },
            video={
                "path": str(adapter.video.path),
                "fps": ARGS.video_fps,
                "frame_count": adapter.video.frames,
                "views": ["third_person", "g1_head_rgb", "g1_wrist_rgb"],
            },
            io_contract_report=str(output_dir / "io_contract_report.json"),
            initial_state_restore_report=str(
                output_dir / "initial_state_restore_report.json"
            ),
            control_target_log=str(output_dir / "control_ticks.json"),
        )
        save_json(output_dir / "minival_report.json", report)
        print(
            f"[WAM G1 MINIVAL] status={run_status} plans={len(plan_rows)} "
            f"success={task_success} video={adapter.video.path}",
            flush=True,
        )
        return 2 if rejected_plan_reasons else 0
    except Exception as error:
        report["status"] = "failed"
        report["errors"].append(f"{type(error).__name__}: {error}")
        report["traceback"] = traceback.format_exc()
        save_json(output_dir / "minival_report.json", report)
        print(report["traceback"], file=sys.stderr)
        return 1
    finally:
        if adapter is not None:
            adapter.close()


if __name__ == "__main__":
    EXIT_CODE = main()
    SIMULATION_APP.close()
    raise SystemExit(EXIT_CODE)
