from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EVAL_SCRIPTS = ROOT / "scripts/eval"
if str(EVAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EVAL_SCRIPTS))

from eval_utils.wam_g1_validation.clients import response_to_plan
from eval_utils.wam_g1_validation.contracts import (
    CameraContract,
    PlanRequest,
    RobotState,
    SafetyConfig,
)
from eval_utils.wam_g1_validation.runtime import ActivePlanExecutor, SafetySupervisor
from evaluate_mobilemanibench_g1_isaac_val import (
    cap_episode_budget,
    infrastructure_failure,
    matching_container_process_ids,
    max_plans_for_episode,
    missing_episode_files,
    required_episode_files,
)
from summarize_mobilemanibench_g1_isaac_val import classify_report, select_episodes


OFFSETS = np.asarray([1, 4, 8, 12, 16, 24], dtype=np.int64)


def request() -> PlanRequest:
    return PlanRequest(
        request_id=101,
        episode_id=7,
        anchor_tick=0,
        anchor_sim_time=0.0,
        instruction="open dishwasher",
        head_rgb=np.zeros((1, 520, 520, 3), dtype=np.uint8),
        wrist_rgb=np.zeros((1, 520, 520, 3), dtype=np.uint8),
        state_condition=np.zeros(6, dtype=np.float32),
        state_history=np.zeros((1, 6), dtype=np.float32),
        timestamps=np.zeros(1, dtype=np.float64),
        anchor_base_pose=np.asarray([10.0, 5.0, np.pi / 2]),
        anchor_base_height=0.8,
        anchor_eef_position=np.asarray([10.0, 5.3, 1.2]),
        anchor_eef_rotation=np.eye(3),
        camera=CameraContract(),
    )


def response(req: PlanRequest) -> dict[str, object]:
    base = np.zeros((len(OFFSETS), 4), dtype=np.float32)
    base[:, 0] = OFFSETS / 4.0
    base[:, 3] = 1.0
    manipulator = np.zeros((len(OFFSETS), 21), dtype=np.float32)
    manipulator[:, 0] = OFFSETS / 4.0
    manipulator[:, 2] = 0.4
    manipulator[:, 3:9] = np.asarray([1, 0, 0, 0, 1, 0], np.float32)
    return {
        "contract": "wam_g1_plan_v1",
        "request_id": req.request_id,
        "episode_id": req.episode_id,
        "anchor_tick": req.anchor_tick,
        "anchor_sim_time": req.anchor_sim_time,
        "output_space": "physical",
        "base_plan_pred": base,
        "manipulator_plan_pred": manipulator,
        "target_tick_offsets": OFFSETS,
        "block_anchor_offsets": np.asarray([0]),
        "io_diagnostics": {
            "state_semantics": "eef_pose_in_current_base_xyz_rpy",
            "output_contract_pass": True,
        },
    }


def state(tick: int) -> RobotState:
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


def test_main_plan_executes_t_plus_one_through_t_plus_four() -> None:
    req = request()
    plan = response_to_plan(
        req, response(req), arrival_sim_time=0.0, wall_latency_s=0.0
    )
    executor = ActivePlanExecutor(
        SafetyConfig(mode="unrestricted", controller_mode="smooth", execute_ticks=4)
    )
    assert executor.accept(plan, req, state(0))
    target, mode = executor.sample(state(3))
    assert mode == "tracking"
    assert target is not None
    # anchor yaw=+90deg，Base-frame +x 在 world 中对应 +y；第4 tick命中offset 4。
    np.testing.assert_allclose(target[0][:2], [10.0, 6.0], atol=1e-8)
    assert executor.last_raw_target is not None
    assert executor.last_trajectory_target is not None
    assert executor.last_feedforward is not None


def test_smooth_controller_limits_acceleration_in_unrestricted_mode() -> None:
    current = state(0)
    config = SafetyConfig(
        mode="unrestricted",
        controller_mode="smooth",
        execute_ticks=4,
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
    command, flags = supervisor.compute(
        current,
        (
            current.base_pose + np.asarray([1.0, 1.0, 0.5]),
            current.eef_position + np.asarray([1.0, 0.0, 0.0]),
            current.eef_rotation,
            current.hand_position,
        ),
        {
            "base_linear_velocity_world": np.asarray([10.0, 10.0]),
            "base_yaw_velocity": 10.0,
            "eef_linear_velocity_world": np.asarray([10.0, 0.0, 0.0]),
            "eef_angular_velocity_world": np.zeros(3),
        },
    )
    dt = 1.0 / config.control_fps
    assert abs(command.base_forward_velocity) <= config.max_base_linear_accel_mps2 * dt
    assert abs(command.base_yaw_velocity) <= config.max_base_yaw_accel_rps2 * dt
    assert flags["base_linear_accel_clamped"]


def test_episode_budget_uses_length_plus_grace_and_hard_cap() -> None:
    plans, ticks = max_plans_for_episode(
        171,
        control_fps=30.0,
        execute_ticks=4,
        grace_seconds=2.0,
        max_seconds=12.0,
    )
    assert ticks == 231
    assert plans == 58
    plans, ticks = max_plans_for_episode(
        400,
        control_fps=30.0,
        execute_ticks=4,
        grace_seconds=2.0,
        max_seconds=12.0,
    )
    assert ticks == 360
    assert plans == 90

    assert cap_episode_budget(
        plans, ticks, max_plans=1, execute_ticks=4
    ) == (1, 4)
    assert cap_episode_budget(
        plans, ticks, max_plans=None, execute_ticks=4
    ) == (90, 360)


def test_container_process_matching_is_scoped_to_episode_and_output() -> None:
    output_root = Path("/tmp/eval-output")
    ps_output = """
      10 python scripts/eval/run_mobilemanibench_g1_isaac_main.py --episode-index 512 --output-dir /tmp/eval-output
      11 conda run python scripts/eval/run_mobilemanibench_g1_isaac_main.py --episode-index 512 --output-dir /tmp/eval-output
      12 python scripts/eval/run_mobilemanibench_g1_isaac_main.py --episode-index 513 --output-dir /tmp/eval-output
      13 python scripts/eval/run_mobilemanibench_g1_isaac_main.py --episode-index 512 --output-dir /tmp/other-output
    """
    assert matching_container_process_ids(
        ps_output, output_root=output_root, episode_index=512
    ) == [10, 11]


def test_infrastructure_failure_markers() -> None:
    assert (
        infrastructure_failure("ISAAC_GPU=3 仅剩 2542 MiB，低于 7000 MiB")
        == "MiB，低于"
    )
    assert infrastructure_failure("127.0.0.1:8000 没有可用的 main WAM 服务")
    assert infrastructure_failure("Error: Container abc is not running")
    assert infrastructure_failure("Isaac 容器 lyh-wam 启动失败")
    assert infrastructure_failure("ordinary task failure") is None


def test_dataset_preflight_requires_parquet_and_two_rgb_streams(tmp_path: Path) -> None:
    paths = required_episode_files(tmp_path, 71253)
    assert [path.relative_to(tmp_path).as_posix() for path in paths] == [
        "data/chunk-071/episode_071253.parquet",
        "videos/chunk-071/observation.images.head/episode_071253.mp4",
        "videos/chunk-071/observation.images.wrist/episode_071253.mp4",
    ]
    assert 71253 in missing_episode_files(
        tmp_path, [{"episode_index": 71253}]
    )
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert not missing_episode_files(tmp_path, [{"episode_index": 71253}])


def test_report_classification_separates_task_and_system_failures() -> None:
    assert classify_report({"status": "passed", "task_success": True}) == "success"
    assert (
        classify_report({"status": "passed", "task_success": False})
        == "task_failure"
    )
    assert classify_report({"status": "failed"}) == "system_error"
    assert classify_report({"status": "safety_rejected"}) == "safety_rejected"


def test_split_selection_keeps_partnet_and_unidoor(tmp_path: Path) -> None:
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "plan_splits.json").write_text(
        json.dumps(
            {"splits": {"val": {"episode_indices": [1, 2]}}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (meta / "episodes.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"episode_index": 1, "tasks": ["close box"], "length": 10}),
                json.dumps({"episode_index": 2, "tasks": ["open window"], "length": 20}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (meta / "source_episodes.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "episode_index": 1,
                        "source_taxonomy": {
                            "asset_type": "partnet",
                            "object_group": "box",
                            "object_path_parts": ["100-joint_0-REVOLUTE"],
                        },
                    }
                ),
                json.dumps(
                    {
                        "episode_index": 2,
                        "source_taxonomy": {
                            "asset_type": "unidoor",
                            "object_group": "window",
                            "object_path_parts": ["200-joint_1-REVOLUTE"],
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    selected = select_episodes(tmp_path, "val")
    assert [row["asset_type"] for row in selected] == ["partnet", "unidoor"]
