"""阶段 5--7 命令行入口共用的 fixture、客户端和环境工厂。"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

from .clients import NpzWamClient, WebsocketWamClient
from .contracts import CameraContract, PlanRequest, SafetyConfig
from .runtime import MockG1Environment, MockWamClient


def synthetic_request(camera: CameraContract, instruction: str) -> PlanRequest:
    head = np.full((4, camera.height, camera.width, 3), 64, dtype=np.uint8)
    wrist = np.full((4, camera.height, camera.width, 3), 128, dtype=np.uint8)
    return PlanRequest(
        request_id=1,
        episode_id=0,
        anchor_tick=0,
        anchor_sim_time=0.0,
        instruction=instruction,
        head_rgb=head,
        wrist_rgb=wrist,
        # 当前 MobileManiBench G1 main 配置只条件化 EEF xyz + roll/pitch/yaw。
        state_condition=np.asarray([0.45, 0.0, 0.9, 0.0, 0.0, 0.0], dtype=np.float32),
        anchor_base_pose=np.zeros(3),
        anchor_eef_position=np.asarray([0.45, 0.0, 0.9]),
        anchor_eef_rotation=np.eye(3),
        camera=camera,
    )


def load_request_fixture(path: Path, camera: CameraContract, instruction: str) -> PlanRequest:
    """读取固定 RGB clip；不允许从 clip 未来帧构造仿真闭环观测。"""
    with np.load(path, allow_pickle=False) as data:
        return PlanRequest(
            request_id=int(data["request_id"].item()) if "request_id" in data else 1,
            episode_id=int(data["episode_id"].item()) if "episode_id" in data else 0,
            anchor_tick=int(data["anchor_tick"].item()) if "anchor_tick" in data else 0,
            anchor_sim_time=float(data["anchor_sim_time"].item()) if "anchor_sim_time" in data else 0.0,
            instruction=instruction,
            head_rgb=data["head_rgb"],
            wrist_rgb=data["wrist_rgb"],
            state_condition=data["state_condition"],
            anchor_base_pose=data["anchor_base_pose"],
            anchor_base_height=(
                float(data["anchor_base_height"].item())
                if "anchor_base_height" in data
                else 0.0
            ),
            anchor_eef_position=data["anchor_eef_position"],
            anchor_eef_rotation=data["anchor_eef_rotation"],
            camera=camera,
        )


def make_wam_client(
    backend: str,
    *,
    host: str,
    port: int,
    stats_path: Path | None,
    plan_npz: Path | None,
    mock_latency_s: float,
):
    if backend == "mock":
        return MockWamClient(latency_s=mock_latency_s)
    if backend == "npz":
        if plan_npz is None:
            raise ValueError("--backend npz 必须提供 --plan-npz")
        return NpzWamClient(plan_npz, latency_s=mock_latency_s)
    if backend == "websocket":
        return WebsocketWamClient(host=host, port=port, stats_path=stats_path)
    raise ValueError(f"未知 WAM backend: {backend}")


def _load_symbol(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError("工厂格式必须为 python.module:function")
    module_name, symbol_name = spec.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    return getattr(module, symbol_name)


def make_environment(
    factory: str,
    *,
    camera: CameraContract,
    safety: SafetyConfig,
    factory_kwargs: dict[str, Any] | None = None,
):
    """真实 Isaac 适配器通过工厂注入，避免 DreamZero 导入 Isaac Lab。"""
    if factory == "mock":
        return MockG1Environment(camera)
    callback = _load_symbol(factory)
    env = callback(camera=camera, safety=safety, **(factory_kwargs or {}))
    required = ("reset", "get_rgb", "state_condition", "step", "close")
    missing = [name for name in required if not callable(getattr(env, name, None))]
    if missing:
        raise TypeError(f"G1 环境适配器缺少方法: {missing}")
    return env
