"""在线 multiblock 请求时序的无模型单元测试。"""

from __future__ import annotations

import importlib.util
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.feature_extraction_utils import BatchFeature

from groot.vla.model.dreamzero.transform.mobile_plan_cotrain import (
    MobileBlockPlanDataCollator,
)
from groot.vla.model.dreamzero.modules.vram_management import AutoWrappedModule
from groot.vla.model.dreamzero.base_vla import VLA


SERVICE_PATH = (
    Path(__file__).resolve().parents[2]
    / "eval_utils"
    / "serve_mobilemanibench_multiblock_wam.py"
)
SPEC = importlib.util.spec_from_file_location("multiblock_service", SERVICE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
MultiBlockSequenceTracker = MODULE.MultiBlockSequenceTracker
MultiBlockMobilePlanPolicy = MODULE.MultiBlockMobilePlanPolicy
override_runtime_stats_paths = MODULE.override_runtime_stats_paths
evaluate_training_dynamics_optional = MODULE.evaluate_training_dynamics_optional


class MultiBlockSequenceTrackerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tracker = MultiBlockSequenceTracker(block_stride=8)

    def advance(self, request_id: int, tick: int, frames: int, prompt: str = "task"):
        return self.tracker.advance(
            episode_id=7,
            request_id=request_id,
            anchor_tick=tick,
            instruction=prompt,
            frame_count=frames,
        )

    def test_cache_rolls_across_training_window_boundary(self) -> None:
        expected = (
            (0, 100, 1, True),
            (1, 108, 9, False),
            (2, 116, 9, False),
            (3, 124, 9, False),
            (4, 132, 9, False),
            (5, 140, 9, False),
        )
        for request_id, (sequence, tick, frames, reset) in enumerate(
            expected, start=1
        ):
            step = self.advance(request_id, tick, frames)
            self.assertEqual(step.sequence_index, sequence)
            self.assertEqual(step.expected_frames, frames)
            self.assertEqual(step.reset_cache, reset)
        self.assertEqual(step.root_tick, 100)

    def test_rejects_wrong_anchor_delta(self) -> None:
        self.advance(1, 100, 1)
        with self.assertRaisesRegex(ValueError, "相隔 8 tick"):
            self.advance(2, 104, 9)

    def test_rejects_missing_history(self) -> None:
        self.advance(1, 100, 1)
        with self.assertRaisesRegex(ValueError, "需要 9 帧"):
            self.advance(2, 108, 1)

    def test_rejects_prompt_change_inside_window(self) -> None:
        self.advance(1, 100, 1)
        with self.assertRaisesRegex(ValueError, "instruction"):
            self.advance(2, 108, 9, prompt="different")

    def test_new_episode_starts_from_single_frame(self) -> None:
        self.advance(1, 100, 1)
        step = self.tracker.advance(
            episode_id=8,
            request_id=1,
            anchor_tick=500,
            instruction="new task",
            frame_count=1,
        )
        self.assertEqual(step.sequence_index, 0)
        self.assertTrue(step.reset_cache)
        self.assertEqual(step.root_tick, 500)


class MultiBlockEvalCollatorTest(unittest.TestCase):
    def setUp(self) -> None:
        # 绕过 tokenizer 构造；这里只测试无未来 action 的形状契约。
        self.collator = MobileBlockPlanDataCollator.__new__(
            MobileBlockPlanDataCollator
        )
        self.collator.num_plan_blocks = 4
        self.collator.plan_waypoints_per_block = 3
        self.collator.base_action_dim = 4
        self.collator.manipulator_action_dim = 21
        self.collator.max_state_dim = 64
        self.batch = {
            "base_action": torch.zeros(1, 4, 3, 4),
            "manipulator_action": torch.zeros(1, 4, 3, 21),
            "base_action_mask": torch.zeros(1, 4, 3, 4, dtype=torch.bool),
            "manipulator_action_mask": torch.zeros(1, 4, 3, 21, dtype=torch.bool),
            "plan_local_offsets": torch.tensor([[2, 4, 8]]),
            "block_anchor_offsets": torch.tensor([[0, 8, 16, 24]]),
            "global_plan_offsets": torch.zeros(1, 12, dtype=torch.int64),
            "state": torch.zeros(1, 4, 64),
        }

    def test_eval_batch_may_omit_future_action(self) -> None:
        self.collator._validate_batch_shapes(self.batch, batch_size=1)

    def test_action_and_mask_must_be_paired(self) -> None:
        self.batch["action"] = torch.zeros(1, 24, 21)
        with self.assertRaisesRegex(ValueError, "同时存在或同时省略"):
            self.collator._validate_batch_shapes(self.batch, batch_size=1)


class RuntimeStatsPathTest(unittest.TestCase):
    def test_overrides_nested_model_loss_and_transform_paths(self) -> None:
        plan = Path("/deploy/meta/dynamic_plan_stats/block_plan.json")
        state = Path("/deploy/meta/stats.json")
        source = {
            "model": {"config": {"plan_stats_path": "/train/plan.json"}},
            "transforms": [
                {"stats_path": "/train/dynamic_plan_stats/block_plan.json"},
                {"state_stats_path": "/train/stats.json"},
            ],
            "unrelated": {"stats_path": "/keep/other_stats.json"},
        }
        result = override_runtime_stats_paths(source, plan, state)
        self.assertEqual(result["model"]["config"]["plan_stats_path"], str(plan))
        self.assertEqual(result["transforms"][0]["stats_path"], str(plan))
        self.assertEqual(result["transforms"][1]["state_stats_path"], str(state))
        self.assertEqual(result["unrelated"]["stats_path"], "/keep/other_stats.json")

    def test_multiblock_dynamic_offsets_are_available(self) -> None:
        base = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0]] * 3, dtype=torch.float32
        ).numpy()
        manipulator = torch.zeros(3, 10, dtype=torch.float32).numpy()
        manipulator[:, 3] = 1.0
        manipulator[:, 7] = 1.0
        report = evaluate_training_dynamics_optional(
            [2, 4, 8], base, manipulator, [0.0] * 6
        )
        self.assertTrue(report["available"])
        self.assertTrue(report["temporal_contract_pass"])
        self.assertEqual(report["target_tick_offsets"].tolist(), [2, 4, 8])


class BatchDeviceTransferTest(unittest.TestCase):
    def test_recurses_into_transformers_batch_feature(self) -> None:
        policy = object.__new__(MultiBlockMobilePlanPolicy)
        policy.torch = torch
        policy.device = torch.device("cpu")
        source = BatchFeature(
            data={"text": torch.ones(1, 2, dtype=torch.int64), "nested": [torch.ones(1)]}
        )
        result = policy._batch_to_device(source)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["text"].device.type, "cpu")
        self.assertEqual(result["nested"][0].device.type, "cpu")


class AutoWrappedModuleDeviceTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 验证 CPU offload 边界")
    def test_moves_cpu_indices_and_stale_cpu_weight_to_computation_device(self) -> None:
        module = AutoWrappedModule(
            torch.nn.Embedding(32, 8),
            offload_dtype=torch.bfloat16,
            offload_device="cpu",
            onload_dtype=torch.bfloat16,
            onload_device="cpu",
            computation_dtype=torch.bfloat16,
            computation_device="cuda",
            vram_limit=None,
        )
        # 模拟父模块搬运后 wrapper 状态与底层权重设备不一致。
        module.state = 2
        indices = torch.tensor([[1, 2]], device="cpu")
        output = module(indices)
        self.assertEqual(output.device.type, "cuda")
        self.assertEqual(output.dtype, torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 验证设备规范化")
    def test_cuda_without_index_does_not_duplicate_cuda_zero_module(self) -> None:
        module = AutoWrappedModule(
            torch.nn.Embedding(32, 8),
            offload_dtype=torch.bfloat16,
            offload_device="cpu",
            onload_dtype=torch.bfloat16,
            onload_device="cpu",
            computation_dtype=torch.bfloat16,
            computation_device="cuda",
            vram_limit=None,
        )
        module.module.to("cuda")
        module.state = 2
        indices = torch.tensor([[1, 2]], device="cuda")
        with mock.patch(
            "groot.vla.model.dreamzero.modules.vram_management.copy.deepcopy",
            wraps=copy.deepcopy,
        ) as deepcopy:
            output = module(indices)
        self.assertEqual(output.device.type, "cuda")
        deepcopy.assert_not_called()


class LowVramPrepareInputDeviceTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 验证低显存输入设备")
    def test_prefers_action_head_explicit_compute_device(self) -> None:
        class InputAdapter:
            def prepare_input(self, inputs):
                return BatchFeature(data={"text": inputs["text"]})

        action_head = SimpleNamespace(
            prepare_input=InputAdapter().prepare_input,
            dtype=torch.bfloat16,
            _device=torch.device("cuda"),
        )
        model = SimpleNamespace(
            validate_inputs=lambda inputs: None,
            backbone=InputAdapter(),
            action_head=action_head,
            # 模拟 T5 挂回 CPU 后 PreTrainedModel.device 的错误推断结果。
            device=torch.device("cpu"),
        )
        _, action_inputs = VLA.prepare_input(
            model, {"text": torch.tensor([[1, 2]], device="cpu")}
        )
        self.assertEqual(action_inputs["text"].device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
