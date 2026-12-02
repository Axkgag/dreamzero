"""WAM 推理客户端、latest-only 异步封装和响应契约。"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from .contracts import PlanRequest, WamPlan


class WamClient(Protocol):
    def infer(self, request: PlanRequest) -> WamPlan: ...

    def reset(self, episode_id: int) -> None: ...


def _physical_response(response: dict[str, Any], stats_path: Path | None) -> dict[str, Any]:
    """必要时调用仓库自己的 MobilePlanTransform.unapply()，不复制统计逻辑。"""
    output_space = str(response.get("output_space", ""))
    if output_space == "physical":
        return response
    if output_space != "normalized":
        raise ValueError("WAM 响应必须显式声明 output_space=normalized/physical")
    if stats_path is None:
        raise ValueError("normalized WAM 响应必须配置 plan stats path")
    from groot.vla.data.transform import MobilePlanTransform

    transform = MobilePlanTransform(stats_path=stats_path)
    base_key = "base_plan_pred" if "base_plan_pred" in response else "base_plan"
    manipulator_key = (
        "manipulator_plan_pred"
        if "manipulator_plan_pred" in response
        else "manipulator_plan"
    )
    physical = transform.unapply(
        {
            "base_action": np.asarray(response[base_key], dtype=np.float32),
            "manipulator_action": np.asarray(
                response[manipulator_key], dtype=np.float32
            ),
        }
    )
    converted = dict(response)
    converted["base_plan_pred"] = np.asarray(physical["base_plan"])
    converted["manipulator_plan_pred"] = np.asarray(physical["manipulator_plan"])
    converted["output_space"] = "physical"
    return converted


def response_to_plan(
    request: PlanRequest,
    response: dict[str, Any],
    *,
    arrival_sim_time: float,
    wall_latency_s: float,
    stats_path: Path | None = None,
) -> WamPlan:
    response = _physical_response(response, stats_path)
    for key, expected in (
        ("request_id", request.request_id),
        ("episode_id", request.episode_id),
        ("anchor_tick", request.anchor_tick),
    ):
        actual = int(response.get(key, -1))
        if actual != expected:
            raise ValueError(f"WAM 响应 {key}={actual}，请求值为 {expected}")
    response_anchor_time = float(response.get("anchor_sim_time", np.nan))
    if not np.isclose(
        response_anchor_time,
        float(request.anchor_sim_time),
        atol=1e-8,
        rtol=0.0,
    ):
        raise ValueError(
            "WAM 响应 anchor_sim_time 与请求不一致: "
            f"{response_anchor_time} != {request.anchor_sim_time}"
        )
    contract = str(response.get("contract", ""))
    if contract and contract != "wam_g1_plan_v2_receding":
        raise ValueError(f"WAM 响应协议不匹配: {contract!r}")
    base_value = response.get("base_plan_pred", response.get("base_plan"))
    manipulator_value = response.get(
        "manipulator_plan_pred", response.get("manipulator_plan")
    )
    offsets_value = response.get(
        "target_tick_offsets", response.get("plan_local_offsets")
    )
    if base_value is None or manipulator_value is None or offsets_value is None:
        raise KeyError("WAM 响应缺少 Base/Manipulator/offset 计划字段")
    base = np.asarray(base_value)
    manipulator = np.asarray(manipulator_value)
    # 网络/本地模型通常保留 batch 维；闭环客户端一次只允许一个请求。
    if base.ndim == 3:
        if base.shape[0] != 1:
            raise ValueError(f"闭环仅支持 batch=1，实际 Base 为 {base.shape}")
        base = base[0]
    if manipulator.ndim == 3:
        if manipulator.shape[0] != 1:
            raise ValueError(f"闭环仅支持 batch=1，实际 Manipulator 为 {manipulator.shape}")
        manipulator = manipulator[0]
    offsets = np.asarray(offsets_value, dtype=np.int64)
    return WamPlan(
        request_id=request.request_id,
        episode_id=request.episode_id,
        anchor_tick=request.anchor_tick,
        anchor_sim_time=request.anchor_sim_time,
        arrival_sim_time=float(arrival_sim_time),
        target_tick_offsets=offsets,
        base_plan=base,
        manipulator_plan=manipulator,
        output_space="physical",
        inference_latency_s=float(response.get("inference_latency_s", wall_latency_s)),
        block_anchor_offsets=response.get("block_anchor_offsets"),
        io_diagnostics=response.get("io_diagnostics"),
        prediction_horizon_ticks=response.get("prediction_horizon_ticks"),
        execution_horizon_ticks=response.get("execution_horizon_ticks"),
        executable_waypoint_indices=response.get("executable_waypoint_indices"),
    )


class WebsocketWamClient:
    """连接独立 DreamZero 进程；Isaac 进程不导入模型运行时。"""

    def __init__(self, host: str, port: int, stats_path: Path | None = None):
        try:
            from eval_utils.policy_client import WebsocketClientPolicy

            self._client = WebsocketClientPolicy(host=host, port=port)
        except ModuleNotFoundError as error:
            if error.name != "openpi_client" and not str(error.name).startswith(
                "openpi_client."
            ):
                raise
            # Isaac 环境无需安装完整 OpenPI；使用同一 WebSocket/msgpack 协议。
            self._client = _DirectWebsocketClientPolicy(host=host, port=port)
        self._stats_path = stats_path

    @staticmethod
    def _payload(request: PlanRequest) -> dict[str, Any]:
        return {
            "contract": "wam_g1_plan_v2_receding",
            "request_id": request.request_id,
            "episode_id": request.episode_id,
            "anchor_tick": request.anchor_tick,
            "anchor_sim_time": request.anchor_sim_time,
            "video.head": request.head_rgb,
            "video.wrist": request.wrist_rgb,
            "timestamps": request.timestamps,
            "state.eef_position": request.state_history[:, :3],
            "state.eef_rotation_rpy": request.state_history[:, 3:6],
            "anchor/base_pose": request.anchor_base_pose,
            "anchor/base_height": request.anchor_base_height,
            "anchor/eef_position": request.anchor_eef_position,
            "anchor/eef_rotation": request.anchor_eef_rotation,
            "prompt": request.instruction,
            "camera_fps": request.camera.control_fps,
            "camera_grid": "head_top_left,wrist_top_right,black_bottom",
        }

    def infer(self, request: PlanRequest) -> WamPlan:
        started = time.perf_counter()
        response = self._client.infer(self._payload(request))
        latency = time.perf_counter() - started
        if not isinstance(response, dict):
            raise TypeError("WAM 服务端必须返回 dict 计划响应")
        return response_to_plan(
            request,
            response,
            # stop-and-plan 等待模型期间 Isaac 不 step，因此 wall latency 不应
            # 累加到仿真时钟；计划抵达时的 sim time 仍等于请求 anchor。
            arrival_sim_time=request.anchor_sim_time,
            wall_latency_s=latency,
            stats_path=self._stats_path,
        )

    def reset(self, episode_id: int) -> None:
        # v2 服务是单进程持久服务。每个 episode 必须显式清空真实观测 buffer 和
        # 模型 KV cache，防止上一任务的图像历史泄漏到新任务。
        response = self._client.reset({"episode_id": int(episode_id)})
        if response not in (None, "reset successful"):
            raise RuntimeError(f"WAM reset 返回异常: {response!r}")


def _pack_array(value: Any) -> Any:
    """与 openpi_client.msgpack_numpy 相同的安全 NumPy 编码。"""
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"msgpack 不支持 dtype={value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def _unpack_array(value: dict[Any, Any]) -> Any:
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=value[b"shape"],
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


class _DirectWebsocketClientPolicy:
    """不依赖 openpi_client 的协议等价客户端。"""

    def __init__(self, host: str, port: int) -> None:
        import msgpack
        from websockets.sync.client import connect

        self._msgpack = msgpack
        self._packer = msgpack.Packer(default=_pack_array)
        self._unpack = partial(msgpack.unpackb, object_hook=_unpack_array)
        self._ws = connect(
            f"ws://{host}:{port}",
            compression=None,
            max_size=None,
        )
        metadata = self._ws.recv()
        if not isinstance(metadata, bytes):
            raise RuntimeError("WAM 服务元数据必须使用二进制 msgpack")
        self.server_metadata = self._unpack(metadata)

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        payload = dict(observation)
        payload["endpoint"] = "infer"
        self._ws.send(self._packer.pack(payload))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"WAM 服务推理失败:\n{response}")
        return self._unpack(response)

    def reset(self, reset_info: dict[str, Any]) -> None:
        payload = dict(reset_info)
        payload["endpoint"] = "reset"
        self._ws.send(self._packer.pack(payload))
        response = self._ws.recv()
        if response != "reset successful":
            raise RuntimeError(f"WAM reset 返回异常: {response!r}")


class NpzWamClient:
    """阶段 5 固定输出回放；NPZ 必须显式存储物理计划。"""

    def __init__(self, path: Path, latency_s: float = 0.0):
        self.path = path
        self.latency_s = float(latency_s)

    def infer(self, request: PlanRequest) -> WamPlan:
        with np.load(self.path, allow_pickle=False) as data:
            response = {
                "request_id": request.request_id,
                "episode_id": request.episode_id,
                "anchor_tick": request.anchor_tick,
                "anchor_sim_time": request.anchor_sim_time,
                "base_plan_pred": data["base_plan"],
                "manipulator_plan_pred": data["manipulator_plan"],
                "target_tick_offsets": data["target_tick_offsets"],
                "output_space": str(data["output_space"].item()),
                "inference_latency_s": self.latency_s,
            }
        return response_to_plan(
            request,
            response,
            arrival_sim_time=request.anchor_sim_time,
            wall_latency_s=self.latency_s,
        )

    def reset(self, episode_id: int) -> None:
        del episode_id


class AsyncLatestOnlyPlanner:
    """单 worker 异步推理；busy 时只保留最新尚未提交的请求。"""

    def __init__(self, client: WamClient):
        self.client = client
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wam-plan")
        self._future: Future[WamPlan] | None = None
        self._pending: PlanRequest | None = None
        self._pending_reset_episode_id: int | None = None
        self.submitted = 0
        self.replaced_pending = 0

    @property
    def busy(self) -> bool:
        return self._future is not None and not self._future.done()

    def submit_latest(self, request: PlanRequest) -> None:
        if self._future is None:
            if self._pending_reset_episode_id is not None:
                self.client.reset(self._pending_reset_episode_id)
                self._pending_reset_episode_id = None
            self._future = self._executor.submit(self.client.infer, request)
            self.submitted += 1
            return
        if self._future.done():
            # 完成结果必须先由 poll() 取走，避免静默丢计划。
            self._pending = request
            return
        if self._pending is not None:
            self.replaced_pending += 1
        self._pending = request

    def poll(self) -> WamPlan | None:
        if self._future is None or not self._future.done():
            return None
        result = self._future.result()
        self._future = None
        if self._pending_reset_episode_id is not None:
            self.client.reset(self._pending_reset_episode_id)
            self._pending_reset_episode_id = None
        if self._pending is not None:
            request = self._pending
            self._pending = None
            self._future = self._executor.submit(self.client.infer, request)
            self.submitted += 1
        return result

    def reset(self, episode_id: int) -> None:
        # Python thread 无法安全取消已开始的模型调用；结果由 episode_id 检查丢弃。
        self._pending = None
        if self._future is None:
            self.client.reset(episode_id)
        else:
            # 同一个 websocket client 不能一边 infer 一边 reset；延迟到旧调用完成。
            self._pending_reset_episode_id = int(episode_id)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)


class CallableWamClient:
    """测试/嵌入式适配器：将任意同步函数包装成严格计划客户端。"""

    def __init__(self, callback: Callable[[PlanRequest], WamPlan]):
        self.callback = callback

    def infer(self, request: PlanRequest) -> WamPlan:
        return self.callback(request)

    def reset(self, episode_id: int) -> None:
        del episode_id
