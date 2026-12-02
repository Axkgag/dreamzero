from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from eval_utils.serve_mobilemanibench_wam import matrix_to_rpy
from eval_utils.wam_g1_validation.cli import synthetic_request
from eval_utils.wam_g1_validation.clients import AsyncLatestOnlyPlanner
from eval_utils.wam_g1_validation.contracts import (
    CameraContract,
    RobotState,
    SafetyConfig,
    WamPlan,
)
from eval_utils.wam_g1_validation.geometry import rotation6d_rows_to_matrix
from eval_utils.wam_g1_validation.geometry import plan_targets_world, rpy_to_matrix
from eval_utils.wam_g1_validation.gt_oracle import GtTrajectoryClient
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

    def test_rotation6d_rows_projects_to_so3(self) -> None:
        value = np.asarray([[1.0, 0.0, 0.0, 0.1, 2.0, 0.0]])
        rotation = rotation6d_rows_to_matrix(value)[0]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-8)
        self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=8)

    def test_checkpoint_server_state_rotation_conversion(self) -> None:
        np.testing.assert_allclose(matrix_to_rpy(np.eye(3)), np.zeros(3), atol=1e-8)

    def test_gt_oracle_reencodes_world_trajectory_to_actual_anchor(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        robot_base = np.zeros((9, 12), dtype=np.float64)
        robot_hand = np.zeros((9, 12), dtype=np.float64)
        robot_joint = np.zeros((9, 2, 3), dtype=np.float64)
        frame = np.arange(9, dtype=np.float64)
        robot_base[:, 0] = 0.1 * frame
        robot_base[:, 1] = -0.02 * frame
        robot_base[:, 5] = 0.01 * frame
        robot_hand[:, 0] = 0.3 + 0.03 * frame
        robot_hand[:, 1] = -0.4 + 0.01 * frame
        robot_hand[:, 2] = 0.7 + 0.02 * frame
        robot_hand[:, 3:6] = np.stack(
            [0.01 * frame, -0.02 * frame, 0.03 * frame], axis=-1
        )
        robot_joint[:, 1, 0] = 0.05 * frame
        client = GtTrajectoryClient(
            robot_base=robot_base,
            robot_hand=robot_hand,
            robot_joint=robot_joint,
            hand_joint_index=1,
            target_tick_offsets=np.asarray([2, 4, 8]),
            plan_stride=8,
        )
        client.reset(request.episode_id)
        plan = client.infer(request)
        base_world, eef_world, rotation_world = plan_targets_world(
            request.anchor_base_pose,
            plan.base_plan,
            plan.manipulator_plan,
            request.anchor_base_height,
        )
        target_frames = np.asarray([2, 4, 8])
        np.testing.assert_allclose(base_world[:, :2], robot_base[target_frames, :2])
        np.testing.assert_allclose(base_world[:, 2], robot_base[target_frames, 5])
        np.testing.assert_allclose(eef_world, robot_hand[target_frames, :3])
        np.testing.assert_allclose(
            rotation_world, rpy_to_matrix(robot_hand[target_frames, 3:6]), atol=1e-8
        )
        np.testing.assert_allclose(
            plan.manipulator_plan[:, 9], robot_joint[target_frames, 1, 0]
        )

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
        np.testing.assert_array_equal(executor.absolute_ticks, [3, 4, 8])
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

    def test_executor_interpolates_from_measured_anchor_through_offset_8(self) -> None:
        request = synthetic_request(self.camera, "test instruction")
        manipulator = np.zeros((3, 10), dtype=np.float64)
        manipulator[:, 0] = [0.2, 0.4, 0.8]
        manipulator[:, 3] = 1.0
        manipulator[:, 7] = 1.0
        manipulator[:, 9] = [0.2, 0.4, 0.8]
        plan = WamPlan(
            request_id=request.request_id,
            episode_id=request.episode_id,
            anchor_tick=request.anchor_tick,
            anchor_sim_time=request.anchor_sim_time,
            arrival_sim_time=request.anchor_sim_time,
            target_tick_offsets=np.asarray([2, 4, 8]),
            base_plan=np.asarray(
                [[0.2, 0.0, 0.0, 1.0], [0.4, 0.0, 0.0, 1.0], [0.8, 0.0, 0.0, 1.0]]
            ),
            manipulator_plan=manipulator,
            output_space="physical",
        )
        initial = RobotState(
            tick=0,
            sim_time=0.0,
            base_pose=np.zeros(3),
            eef_position=np.zeros(3),
            eef_rotation=np.eye(3),
            joint_position=np.zeros(3),
            joint_lower=np.full(3, -1.0),
            joint_upper=np.full(3, 1.0),
            hand_position=0.0,
        )
        executor = ActivePlanExecutor(
            SafetyConfig(mode="unrestricted", execute_ticks=8)
        )
        self.assertTrue(executor.accept(plan, request, initial))
        np.testing.assert_array_equal(executor.absolute_ticks, [0, 2, 4, 8])

        first, mode = executor.sample(initial)
        self.assertEqual(mode, "tracking")
        assert first is not None
        np.testing.assert_allclose(first[0], [0.1, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(first[1], [0.1, 0.0, 0.0], atol=1e-12)
        self.assertAlmostEqual(first[3], 0.1)

        before_endpoint = RobotState(
            tick=7,
            sim_time=7.0 / 30.0,
            base_pose=initial.base_pose,
            eef_position=initial.eef_position,
            eef_rotation=initial.eef_rotation,
            joint_position=initial.joint_position,
            joint_lower=initial.joint_lower,
            joint_upper=initial.joint_upper,
        )
        endpoint, mode = executor.sample(before_endpoint)
        self.assertEqual(mode, "tracking")
        assert endpoint is not None
        np.testing.assert_allclose(endpoint[0], [0.8, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(endpoint[1], [0.8, 0.0, 0.0], atol=1e-12)

        exhausted = RobotState(
            tick=8,
            sim_time=8.0 / 30.0,
            base_pose=initial.base_pose,
            eef_position=initial.eef_position,
            eef_rotation=initial.eef_rotation,
            joint_position=initial.joint_position,
            joint_lower=initial.joint_lower,
            joint_upper=initial.joint_upper,
        )
        self.assertEqual(executor.sample(exhausted)[1], "commit_exhausted")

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

    def test_base_lateral_error_adds_direction_aware_yaw_correction(self) -> None:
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
        supervisor = SafetySupervisor(
            SafetyConfig(
                mode="unrestricted",
                base_lateral_gain_rps_per_m=2.0,
                max_base_lateral_correction_rps=0.15,
            )
        )
        eef_targets = (state.eef_position, state.eef_rotation, 0.0)

        forward_command, forward_flags = supervisor.compute(
            state,
            (np.asarray([0.1, 0.1, 0.0]), *eef_targets),
        )
        self.assertAlmostEqual(forward_command.base_yaw_velocity, 0.15)
        self.assertAlmostEqual(forward_flags["base_lateral_error_m"], 0.1)
        self.assertAlmostEqual(
            forward_flags["base_lateral_yaw_correction_rps"], 0.15
        )

        reverse_command, reverse_flags = supervisor.compute(
            state,
            (np.asarray([-0.1, 0.05, 0.0]), *eef_targets),
        )
        self.assertAlmostEqual(reverse_command.base_yaw_velocity, -0.1)
        self.assertAlmostEqual(
            reverse_flags["base_lateral_yaw_correction_rps"], -0.1
        )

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
