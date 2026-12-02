from __future__ import annotations

import numpy as np

from eval_utils.serve_mobilemanibench_wam import derive_flow_sampling_seed
from eval_utils.wam_g1_validation.clients import WebsocketWamClient, response_to_plan
from eval_utils.wam_g1_validation.contracts import (
    CameraContract,
    PlanRequest,
    RobotState,
    SafetyConfig,
)
from eval_utils.wam_g1_validation.runtime import ActivePlanExecutor, SafetySupervisor
from groot.vla.utils.mobilemanibench_receding_horizon import (
    RealObservationBuffer,
    TimedMobileObservation,
)


OFFSETS = np.asarray([1, 2, 4, 8, 16, 32, 48], dtype=np.int64)
ANCHORS = np.asarray([0, 48, 96, 144], dtype=np.int64)


def _request(count: int = 16) -> PlanRequest:
    anchor_time = count / 30.0
    state = np.zeros((count, 6), dtype=np.float32)
    state[:, 0] = np.linspace(0.2, 0.3, count)
    return PlanRequest(
        request_id=101,
        episode_id=7,
        anchor_tick=count,
        anchor_sim_time=anchor_time,
        instruction="open dishwasher",
        head_rgb=np.zeros((count, 520, 520, 3), dtype=np.uint8),
        wrist_rgb=np.zeros((count, 520, 520, 3), dtype=np.uint8),
        state_condition=state[-1],
        state_history=state,
        timestamps=np.arange(1, count + 1, dtype=np.float64) / 30.0,
        anchor_base_pose=np.asarray([10.0, 5.0, np.pi / 2]),
        anchor_base_height=0.8,
        anchor_eef_position=np.asarray([10.0, 5.3, 1.2]),
        anchor_eef_rotation=np.eye(3),
        camera=CameraContract(),
    )


def _response(request: PlanRequest) -> dict[str, object]:
    base = np.zeros((len(OFFSETS), 4), dtype=np.float32)
    base[:, 0] = OFFSETS / 16.0
    base[:, 3] = 1.0
    manipulator = np.zeros((len(OFFSETS), 21), dtype=np.float32)
    manipulator[:, 0] = OFFSETS / 16.0
    manipulator[:, 2] = 0.4
    manipulator[:, 3:9] = np.asarray([1, 0, 0, 0, 1, 0], np.float32)
    return {
        "contract": "wam_g1_plan_v2_receding",
        "request_id": request.request_id,
        "episode_id": request.episode_id,
        "anchor_tick": request.anchor_tick,
        "anchor_sim_time": request.anchor_sim_time,
        "output_space": "physical",
        "base_plan_pred": base,
        "manipulator_plan_pred": manipulator,
        "target_tick_offsets": OFFSETS,
        "block_anchor_offsets": ANCHORS,
        "prediction_horizon_ticks": 48,
        "execution_horizon_ticks": 16,
        "executable_waypoint_indices": np.asarray([0, 1, 2, 3, 4]),
    }


def _state(tick: int) -> RobotState:
    return RobotState(
        tick=tick,
        sim_time=tick / 30.0,
        base_pose=np.asarray([10.0, 5.0, np.pi / 2]),
        base_height=0.8,
        eef_position=np.asarray([10.0, 5.3, 1.2]),
        eef_rotation=np.eye(3),
        joint_position=np.zeros(2),
        joint_lower=-np.ones(2),
        joint_upper=np.ones(2),
    )


def test_v2_payload_preserves_observation_time_alignment() -> None:
    request = _request()
    payload = WebsocketWamClient._payload(request)
    assert payload["contract"] == "wam_g1_plan_v2_receding"
    assert payload["video.head"].shape[0] == 16
    assert payload["state.eef_position"].shape == (16, 3)
    assert payload["state.eef_rotation_rpy"].shape == (16, 3)
    np.testing.assert_array_equal(payload["timestamps"], request.timestamps)
    np.testing.assert_array_equal(
        payload["state.eef_position"][-1], request.state_condition[:3]
    )


def test_t_plus_16_hits_offset_16_in_the_immutable_anchor_frame() -> None:
    request = _request()
    plan = response_to_plan(
        request,
        _response(request),
        arrival_sim_time=request.anchor_sim_time,
        wall_latency_s=0.0,
    )
    current = _state(request.anchor_tick)
    executor = ActivePlanExecutor(
        SafetyConfig(mode="unrestricted", execute_ticks=16)
    )
    assert executor.accept(plan, request, current)

    target, mode = executor.sample(_state(request.anchor_tick + 15))
    assert mode == "tracking"
    assert target is not None
    base_world, eef_world, _, _ = target
    # anchor yaw=+90deg，所以 Base-frame +x 会映射到 world +y。
    np.testing.assert_allclose(base_world[:2], [10.0, 6.0], atol=1e-8)
    np.testing.assert_allclose(eef_world, [10.0, 6.0, 1.2], atol=1e-8)


def test_executor_adds_measured_offset_zero_and_exposes_raw_and_fitted_targets() -> None:
    request = _request()
    plan = response_to_plan(
        request,
        _response(request),
        arrival_sim_time=request.anchor_sim_time,
        wall_latency_s=0.0,
    )
    current = _state(request.anchor_tick)
    executor = ActivePlanExecutor(
        SafetyConfig(mode="unrestricted", controller_mode="smooth", execute_ticks=16)
    )
    assert executor.accept(plan, request, current)
    np.testing.assert_allclose(executor.base_world[0], current.base_pose)
    np.testing.assert_allclose(executor.eef_world[0], current.eef_position)
    target, mode = executor.sample(current)
    assert mode == "tracking"
    assert target is not None
    assert executor.last_raw_target is not None
    assert executor.last_trajectory_target is not None
    assert executor.last_feedforward is not None
    np.testing.assert_allclose(target[0], executor.last_trajectory_target[0])


def test_smoothed_supervisor_limits_speed_and_acceleration_even_when_gate_is_unrestricted() -> None:
    state = _state(16)
    config = SafetyConfig(
        mode="unrestricted",
        controller_mode="smooth",
        execute_ticks=16,
        max_base_linear_mps=1.0,
        max_base_yaw_rps=1.0,
        max_base_linear_accel_mps2=0.30,
        max_base_yaw_accel_rps2=0.60,
        max_eef_linear_mps=1.0,
        max_eef_angular_rps=1.0,
        max_eef_linear_accel_mps2=0.30,
        max_eef_angular_accel_rps2=0.60,
    )
    supervisor = SafetySupervisor(config)
    targets = (
        state.base_pose + np.asarray([1.0, 1.0, 0.5]),
        state.eef_position + np.asarray([1.0, 0.0, 0.0]),
        state.eef_rotation,
        state.hand_position,
    )
    feedforward = {
        "base_linear_velocity_world": np.asarray([10.0, 10.0]),
        "base_yaw_velocity": 10.0,
        "eef_linear_velocity_world": np.asarray([10.0, 0.0, 0.0]),
        "eef_angular_velocity_world": np.zeros(3),
    }
    command, flags = supervisor.compute(state, targets, feedforward)
    dt = 1.0 / config.control_fps
    assert abs(command.base_forward_velocity) <= config.max_base_linear_accel_mps2 * dt + 1e-12
    assert abs(command.base_yaw_velocity) <= config.max_base_yaw_accel_rps2 * dt + 1e-12
    eef_velocity = (command.eef_position_target - state.eef_position) / dt
    assert np.linalg.norm(eef_velocity) <= config.max_eef_linear_accel_mps2 * dt + 1e-12
    assert flags["base_linear_accel_clamped"]
    assert flags["eef_linear_accel_clamped"]


def test_response_rejects_wrong_execution_waypoints() -> None:
    request = _request()
    response = _response(request)
    response["executable_waypoint_indices"] = np.asarray([0, 1, 2, 3])
    try:
        response_to_plan(
            request,
            response,
            arrival_sim_time=request.anchor_sim_time,
            wall_latency_s=0.0,
        )
    except ValueError as error:
        assert "executable_waypoint_indices" in str(error)
    else:
        raise AssertionError("错误的 executable waypoint 集合未被拒绝")


def test_real_history_uses_only_complete_48_tick_blocks() -> None:
    buffer = RealObservationBuffer()
    for tick in range(65):
        value = np.asarray([tick], dtype=np.float32)
        buffer.append(
            TimedMobileObservation(
                timestamp=tick / 30.0,
                head_rgb=value,
                wrist_rgb=value,
                eef_position=np.repeat(value, 3),
                eef_rotation_rpy=np.repeat(value, 3),
            )
        )
        if tick in (16, 32):
            # 16/32 tick 只有部分 block，不能伪装成训练时的 9 帧完整 block。
            assert [len(block) for block in buffer.rebuild_sequence()] == [1]
        if tick in (48, 64):
            assert [len(block) for block in buffer.rebuild_sequence()] == [1, 9]
            assert buffer.rebuild_sequence()[-1][-1].timestamp == tick / 30.0


def test_flow_sampling_seed_is_deterministic_but_not_reused_across_requests() -> None:
    kwargs = {
        "base_seed": 1140,
        "episode_id": 71253,
        "request_id": 3,
        "block_index": 2,
        "block_anchor_tick": 96,
    }
    seed = derive_flow_sampling_seed(**kwargs)
    assert seed == derive_flow_sampling_seed(**kwargs)
    assert 0 <= seed <= 0x7FFFFFFF
    assert seed != derive_flow_sampling_seed(**{**kwargs, "request_id": 4})
    assert seed != derive_flow_sampling_seed(**{**kwargs, "block_index": 3})
    assert seed != derive_flow_sampling_seed(**{**kwargs, "episode_id": 71254})
