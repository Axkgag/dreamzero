from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from eval_utils.serve_mobilemanibench_plan_main import matrix_to_rpy
from eval_utils.wam_g1_validation.cli import synthetic_request
from eval_utils.wam_g1_validation.clients import (
    AsyncLatestOnlyPlanner,
    _pack_array,
    _unpack_array,
)
from eval_utils.wam_g1_validation.contracts import (
    CameraContract,
    RobotState,
    SafetyConfig,
    WamPlan,
)
from eval_utils.wam_g1_validation.dynamics import evaluate_plan_dynamics
from eval_utils.wam_g1_validation.geometry import pose_world_to_base, rotation6d_rows_to_matrix
from eval_utils.wam_g1_validation.runtime import (
    ActivePlanExecutor,
    MockG1Environment,
    MockWamClient,
    RandomTaskSampler,
    SafeClosedLoopRunner,
    SafetySupervisor,
    Stage5OpenLoopValidator,
)


class WamG1ValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = CameraContract(width=32, height=16, control_fps=30.0)

    def test_camera_grid_places_head_and_wrist_on_top_row(self) -> None:
        head = np.full((2, 16, 32, 3), 17, dtype=np.uint8)
        wrist = np.full((2, 16, 32, 3), 29, dtype=np.uint8)
        grid = self.camera.make_grid(head, wrist)
        self.assertEqual(grid.shape, (2, 32, 64, 3))
        self.assertTrue(np.all(grid[:, :16, :32] == 17))
        self.assertTrue(np.all(grid[:, :16, 32:] == 29))
        self.assertTrue(np.all(grid[:, 16:] == 0))

    def test_openpi_free_msgpack_numpy_roundtrip(self) -> None:
        import msgpack

        source = {
            "rgb": np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
            "state": np.asarray([1.5, -2.0], dtype=np.float32),
        }
        encoded = msgpack.packb(source, default=_pack_array)
        decoded = msgpack.unpackb(encoded, object_hook=_unpack_array)
        np.testing.assert_array_equal(decoded["rgb"], source["rgb"])
        np.testing.assert_array_equal(decoded["state"], source["state"])

    def test_rotation6d_rows_projects_to_so3(self) -> None:
        value = np.asarray([[1.0, 0.0, 0.0, 0.1, 2.0, 0.0]])
        rotation = rotation6d_rows_to_matrix(value)[0]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-8)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=8)

    def test_training_dynamics_rejects_impossible_first_eef_jump(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        base = np.asarray([[0.0, 0.0, 0.0, 1.0]])
        manipulator = np.asarray(
            [[0.87, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5]]
        )
        report = evaluate_plan_dynamics(
            np.asarray([1]), base, manipulator, request.state_condition
        )
        self.assertFalse(report["temporal_contract_pass"])
        self.assertFalse(report["eef_translation_from_anchor_m"]["pass"][0])
        self.assertGreater(
            report["eef_translation_from_anchor_m"]["actual"][0],
            report["eef_translation_from_anchor_m"]["limit"][0],
        )

    def test_checkpoint_server_state_rotation_conversion(self) -> None:
        np.testing.assert_allclose(matrix_to_rpy(np.eye(3)), np.zeros(3), atol=1e-8)

    def test_world_eef_pose_is_converted_to_training_base_frame(self) -> None:
        base_pose = np.asarray([1.0, 2.0, np.pi / 2.0])
        position_world = np.asarray([1.0, 3.0, 0.8])
        rotation_world = np.asarray(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        position_base, rotation_base = pose_world_to_base(
            base_pose, position_world, rotation_world
        )
        np.testing.assert_allclose(position_base, [1.0, 0.0, 0.8], atol=1e-8)
        np.testing.assert_allclose(rotation_base, np.eye(3), atol=1e-8)

    def test_normalized_plan_is_never_accepted_by_control_contract(self) -> None:
        with self.assertRaisesRegex(ValueError, "physical"):
            WamPlan(
                request_id=1,
                episode_id=0,
                anchor_tick=0,
                anchor_sim_time=0.0,
                arrival_sim_time=0.0,
                target_tick_offsets=np.asarray([1]),
                base_plan=np.asarray([[0.0, 0.0, 0.0, 1.0]]),
                manipulator_plan=np.asarray([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5]]),
                output_space="normalized",
            )

    def test_executor_drops_stale_prefix_and_limits_commit_ticks(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        plan = MockWamClient(offsets=(1, 4, 8)).infer(request)
        state = RobotState(
            tick=3,
            sim_time=0.1,
            base_pose=np.zeros(3),
            eef_position=np.asarray([0.45, 0.0, 0.9]),
            eef_rotation=np.eye(3),
            joint_position=np.zeros(3),
            joint_lower=np.full(3, -1.0),
            joint_upper=np.full(3, 1.0),
        )
        executor = ActivePlanExecutor(SafetyConfig(execute_ticks=2, plan_timeout_s=1.0))
        self.assertTrue(executor.accept(plan, request, state))
        np.testing.assert_array_equal(executor.absolute_ticks, [4, 8])
        self.assertEqual(executor.commit_end_tick, 5)
        later = RobotState(
            tick=6,
            sim_time=0.2,
            base_pose=state.base_pose,
            eef_position=state.eef_position,
            eef_rotation=state.eef_rotation,
            joint_position=state.joint_position,
            joint_lower=state.joint_lower,
            joint_upper=state.joint_upper,
        )
        self.assertEqual(executor.sample(later)[1], "commit_exhausted")

    def test_executor_rejects_low_confidence_yaw_before_unit_projection(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        plan = WamPlan(
            request_id=request.request_id,
            episode_id=request.episode_id,
            anchor_tick=request.anchor_tick,
            anchor_sim_time=request.anchor_sim_time,
            arrival_sim_time=request.anchor_sim_time,
            target_tick_offsets=np.asarray([1]),
            base_plan=np.asarray([[0.0, 0.0, 0.02, 0.10]]),
            manipulator_plan=np.asarray(
                [[0.4, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5]]
            ),
        )
        state = RobotState(
            tick=0,
            sim_time=0.0,
            base_pose=np.zeros(3),
            eef_position=np.asarray([0.4, 0.0, 0.8]),
            eef_rotation=np.eye(3),
            joint_position=np.zeros(3),
            joint_lower=np.full(3, -1.0),
            joint_upper=np.full(3, 1.0),
        )
        executor = ActivePlanExecutor(SafetyConfig())
        self.assertFalse(executor.accept(plan, request, state))
        self.assertIn("base_yaw_vector_norm", executor.rejected)

    def test_unrestricted_executor_accepts_plan_that_strict_mode_rejects(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        plan = WamPlan(
            request_id=request.request_id,
            episode_id=request.episode_id,
            anchor_tick=request.anchor_tick,
            anchor_sim_time=request.anchor_sim_time,
            arrival_sim_time=request.anchor_sim_time,
            target_tick_offsets=np.asarray([1]),
            base_plan=np.asarray([[0.4, 0.0, 0.02, 0.10]]),
            manipulator_plan=np.asarray(
                [[0.87, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0]]
            ),
            io_diagnostics={"output_contract_pass": False},
        )
        state = RobotState(
            tick=0,
            sim_time=0.0,
            base_pose=np.zeros(3),
            eef_position=np.asarray([0.45, 0.0, 0.9]),
            eef_rotation=np.eye(3),
            joint_position=np.zeros(3),
            joint_lower=np.full(3, -1.0),
            joint_upper=np.full(3, 1.0),
        )
        executor = ActivePlanExecutor(SafetyConfig(mode="unrestricted"))
        self.assertTrue(executor.accept(plan, request, state))
        self.assertEqual(executor.rejected, [])

    def test_executor_timeout_stops_before_sampling_old_plan(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        plan = MockWamClient(offsets=(4, 8)).infer(request)
        initial = RobotState(
            tick=0,
            sim_time=0.0,
            base_pose=np.zeros(3),
            eef_position=np.asarray([0.45, 0.0, 0.9]),
            eef_rotation=np.eye(3),
            joint_position=np.zeros(3),
            joint_lower=np.full(3, -1.0),
            joint_upper=np.full(3, 1.0),
        )
        executor = ActivePlanExecutor(SafetyConfig(execute_ticks=4, plan_timeout_s=0.1))
        self.assertTrue(executor.accept(plan, request, initial))
        stale = RobotState(
            tick=1,
            sim_time=0.2,
            base_pose=initial.base_pose,
            eef_position=initial.eef_position,
            eef_rotation=initial.eef_rotation,
            joint_position=initial.joint_position,
            joint_lower=initial.joint_lower,
            joint_upper=initial.joint_upper,
        )
        self.assertEqual(executor.sample(stale)[1], "plan_timeout")

    def test_safety_supervisor_clamps_all_velocity_classes(self) -> None:
        state = RobotState(
            tick=0,
            sim_time=0.0,
            base_pose=np.zeros(3),
            eef_position=np.asarray([0.4, 0.0, 0.8]),
            eef_rotation=np.eye(3),
            joint_position=np.zeros(4),
            joint_lower=np.full(4, -1.0),
            joint_upper=np.full(4, 1.0),
        )
        config = SafetyConfig(
            max_base_linear_mps=0.05,
            max_base_yaw_rps=0.1,
            max_eef_linear_mps=0.03,
            max_eef_angular_rps=0.1,
        )
        command, flags = SafetySupervisor(config).compute(
            state,
            (
                np.asarray([2.0, 0.0, 2.0]),
                np.asarray([5.0, 5.0, 5.0]),
                np.asarray([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
                2.0,
            ),
        )
        self.assertLessEqual(abs(command.base_forward_velocity), 0.05)
        self.assertLessEqual(abs(command.base_yaw_velocity), 0.1)
        self.assertLessEqual(np.linalg.norm(command.eef_position_target - state.eef_position), 0.03 / 30.0 + 1e-12)
        self.assertTrue(flags["workspace_clamped"])
        self.assertTrue(flags["base_linear_clamped"])
        self.assertEqual(command.hand_target, 1.0)

    def test_unrestricted_supervisor_does_not_apply_software_clamps(self) -> None:
        state = RobotState(
            tick=0,
            sim_time=0.0,
            base_pose=np.zeros(3),
            eef_position=np.asarray([0.4, 0.0, 0.8]),
            eef_rotation=np.eye(3),
            joint_position=np.zeros(4),
            joint_lower=np.full(4, -1.0),
            joint_upper=np.full(4, 1.0),
        )
        target_position = np.asarray([5.0, 5.0, 5.0])
        target_rotation = np.asarray(
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        command, flags = SafetySupervisor(
            SafetyConfig(
                mode="unrestricted",
                max_base_linear_mps=0.01,
                max_base_yaw_rps=0.01,
                max_eef_linear_mps=0.01,
                max_eef_angular_rps=0.01,
            )
        ).compute(
            state,
            (np.asarray([2.0, 0.0, 2.0]), target_position, target_rotation, 2.0),
        )
        self.assertGreater(abs(command.base_forward_velocity), 0.01)
        self.assertGreater(abs(command.base_yaw_velocity), 0.01)
        np.testing.assert_array_equal(command.eef_position_target, target_position)
        np.testing.assert_array_equal(command.eef_rotation_target, target_rotation)
        self.assertEqual(command.hand_target, 2.0)
        self.assertTrue(flags["unrestricted"])
        self.assertFalse(flags["workspace_clamped"])
        self.assertTrue(np.all(command.joint_lower == -1e6))
        self.assertTrue(np.all(command.joint_upper == 1e6))

    def test_random_task_sampling_is_seed_stable(self) -> None:
        sampler = RandomTaskSampler()
        first = sampler.sample(1140)
        second = sampler.sample(1140)
        self.assertEqual(first.scene_index, second.scene_index)
        self.assertEqual(first.object_index, second.object_index)
        np.testing.assert_array_equal(first.object_pose, second.object_pose)
        np.testing.assert_array_equal(first.initial_base_pose, second.initial_base_pose)
        np.testing.assert_array_equal(first.goal_pose, second.goal_pose)

    def test_stage5_is_ghost_only_and_stage6_preserves_failure(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = Stage5OpenLoopValidator(MockWamClient(), root / "stage5").run(request)
            self.assertTrue(report["ghost_only"])
            self.assertFalse(report["closed_loop_execution"])
            self.assertTrue((root / "stage5" / "stage5_ghost_replay.svg").is_file())

            env = MockG1Environment(self.camera)
            planner = AsyncLatestOnlyPlanner(MockWamClient())
            try:
                runner = SafeClosedLoopRunner(
                    env,
                    planner,
                    SafetyConfig(execute_ticks=2),
                    root / "stage6",
                    self.camera,
                    replan_interval_ticks=4,
                    realtime_pacing=False,
                )
                summary = runner.run_episode(0, RandomTaskSampler().sample(1140), 12)
                self.assertFalse(summary["success"])
                self.assertEqual(summary["failure_data_policy"], "always_preserve")
                episode_dir = root / "stage6" / "episode_000000"
                self.assertTrue((episode_dir / "summary.json").is_file())
                self.assertTrue((episode_dir / "ticks.jsonl").is_file())
            finally:
                planner.close()
                env.close()


if __name__ == "__main__":
    unittest.main()
