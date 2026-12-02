#!/usr/bin/env python3
"""从官方 episode 构造与 WAM 在线请求完全同构的固定首帧 fixture。"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_utils.wam_g1_validation.geometry import matrix_to_rpy, pose_world_to_base


def euler_rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def read_rgb_frame(path: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame_bgr = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"无法读取 {path} 第 {frame_index} 帧")
    return np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    episode_dir = (
        args.dataset_root.resolve()
        / "reference"
        / f"episode_{args.episode_index:06d}"
    )
    with (episode_dir / "state_infos.pkl").open("rb") as handle:
        state = pickle.load(handle)

    base_world = np.asarray(state["robot_base"], dtype=np.float64)[args.frame_index]
    eef_world = np.asarray(state["robot_hand"], dtype=np.float64)[args.frame_index]
    base_pose = np.asarray([base_world[0], base_world[1], base_world[5]])
    eef_position = eef_world[:3]
    eef_rotation = euler_rpy_to_matrix(eef_world[3:6])
    position_base, rotation_base = pose_world_to_base(
        base_pose, eef_position, eef_rotation, float(base_world[2])
    )
    state_condition = np.concatenate(
        [position_base, matrix_to_rpy(rotation_base)]
    ).astype(np.float32)

    head = read_rgb_frame(episode_dir / "rgb_image_head.mp4", args.frame_index)
    wrist = read_rgb_frame(episode_dir / "rgb_image_arm.mp4", args.frame_index)
    if head.shape != (520, 520, 3) or wrist.shape != (520, 520, 3):
        raise ValueError(f"官方相机应为 520x520 RGB，实际为 {head.shape}/{wrist.shape}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        request_id=np.asarray(args.episode_index * 1000 + args.frame_index + 1),
        episode_id=np.asarray(args.episode_index),
        anchor_tick=np.asarray(args.frame_index),
        anchor_sim_time=np.asarray(args.frame_index / 30.0),
        head_rgb=head[None],
        wrist_rgb=wrist[None],
        state_condition=state_condition,
        anchor_base_pose=base_pose,
        anchor_base_height=np.asarray(base_world[2]),
        anchor_eef_position=eef_position,
        anchor_eef_rotation=eef_rotation,
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "episode_index": args.episode_index,
                "frame_index": args.frame_index,
                "head_shape": list(head.shape),
                "wrist_shape": list(wrist.shape),
                "state_condition": state_condition.tolist(),
                "state_semantics": "eef_pose_in_current_base_xyz_rpy",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
