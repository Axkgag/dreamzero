from __future__ import annotations

import unittest

import numpy as np

from eval_utils.wam_g1_validation.dynamics import evaluate_plan_dynamics


class MobileManiBenchPlanDynamicsOffsetsTest(unittest.TestCase):
    def test_multiblock_offsets_are_available_and_accept_zero_motion(self) -> None:
        offsets = np.asarray([2, 4, 8], dtype=np.int64)
        base = np.tile(
            np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            (len(offsets), 1),
        )
        state = np.asarray([0.45, 0.0, 0.90, 0.0, 0.0, 0.0], dtype=np.float64)
        manipulator = np.zeros((len(offsets), 10), dtype=np.float64)
        manipulator[:, :3] = state[:3]
        manipulator[:, 3] = 1.0
        manipulator[:, 7] = 1.0

        report = evaluate_plan_dynamics(offsets, base, manipulator, state)

        self.assertEqual(report["target_tick_offsets"].tolist(), [2, 4, 8])
        self.assertTrue(report["temporal_contract_pass"])

    def test_multiblock_offset_two_still_rejects_impossible_motion(self) -> None:
        offsets = np.asarray([2, 4, 8], dtype=np.int64)
        base = np.tile(
            np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            (len(offsets), 1),
        )
        base[0, 0] = 1.0
        state = np.asarray([0.45, 0.0, 0.90, 0.0, 0.0, 0.0], dtype=np.float64)
        manipulator = np.zeros((len(offsets), 10), dtype=np.float64)
        manipulator[:, :3] = state[:3]
        manipulator[:, 3] = 1.0
        manipulator[:, 7] = 1.0

        report = evaluate_plan_dynamics(offsets, base, manipulator, state)

        self.assertFalse(report["temporal_contract_pass"])
        self.assertFalse(report["base_translation_from_anchor_m"]["pass"][0])


if __name__ == "__main__":
    unittest.main()
