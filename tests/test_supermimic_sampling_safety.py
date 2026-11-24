r"""用途：
Reference 6a9ba33 sampler guards, isolated from legacy task behavior.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_sampling_safety.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import importlib.util
import unittest
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location(
    "supermimic_sampling_safety",
    Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/supermimic/sampling.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
ReturnSampler = MODULE.ReturnSampler


class SamplingNumericalSafetyTests(unittest.TestCase):
    def make_sampler(self, lengths=(251, 203), **kwargs):
        return ReturnSampler(torch.tensor(lengths), 50.0, min_remaining_steps=50, numerical_safety=True, **kwargs)

    def test_healthy_distribution_and_draws_match_unprotected_sampler(self):
        safe = self.make_sampler()
        original = ReturnSampler(safe.lengths, 50.0, min_remaining_steps=50)
        bins = torch.tensor([0, 0, 1, 3, 6, 7])
        returns = torch.tensor([0.1, 0.3, -1.0, 0.8, 0.7, 0.4])
        for sampler in (safe, original):
            sampler.update(bins, returns)
        torch.testing.assert_close(safe.probabilities(), original.probabilities(), rtol=0, atol=0)
        torch.manual_seed(15)
        actual = safe.sample(1000)
        torch.manual_seed(15)
        expected = original.sample(1000)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
        self.assertEqual(safe.metrics()["sampling_safety_return_clamps"], 0)
        self.assertFalse(any("safety" in key for key in original.metrics()))

    def test_update_uses_reference_normalized_bounds_before_bin_aggregation(self):
        sampler = self.make_sampler(lengths=(351,), ema=1.0)
        values = torch.tensor([float("nan"), float("inf"), -float("inf"), -1e30, 1e30, 0.5, -1.0])
        sampler.update(torch.arange(7), values)
        torch.testing.assert_close(sampler.returns, torch.tensor([0.0, 1.0, -3.2, -3.2, 1.0, 0.5, -1.0]))
        metrics = sampler.metrics()
        self.assertEqual(metrics["sampling_safety_nonfinite_returns"], 3)
        self.assertEqual(metrics["sampling_safety_return_clamps"], 2)
        # Healthy bin collisions still use GMT's mean-then-EMA, not the
        # reference's duplicate-index index_put behavior.
        sampler.update(torch.tensor([0, 0]), torch.tensor([-float("inf"), 0.8]))
        self.assertAlmostEqual(sampler.returns[0].item(), -1.2, places=6)

    def test_corrupt_loaded_statistics_are_repaired_and_sampler_stays_valid(self):
        sampler = self.make_sampler()
        state = sampler.state_dict()
        state["returns"][:5] = torch.tensor([float("nan"), float("inf"), -float("inf"), 3e38, -3e38])
        state["past_weight"][:4] = torch.tensor([float("nan"), float("inf"), -float("inf"), -1.0])
        sampler.load_state_dict(state)
        torch.testing.assert_close(sampler.returns[:3], torch.zeros(3))
        probabilities = sampler.probabilities()
        self.assertTrue(torch.isfinite(probabilities).all())
        self.assertTrue((probabilities >= 0).all())
        torch.testing.assert_close(probabilities.sum(), torch.tensor(1.0))
        # Even -25 * finite float32 extremes overflows; clamping the logits
        # handles those values while a stabilized softmax alone cannot.
        metrics = sampler.metrics()
        self.assertEqual(metrics["sampling_safety_logit_clamped_bins"], 2)
        self.assertEqual(metrics["sampling_safety_nonfinite_returns"], 3)
        self.assertEqual(metrics["sampling_safety_history_repairs"], 4)
        motion, frame = sampler.sample(10000)
        self.assertTrue((sampler.lengths[motion] - 1 - frame >= 50).all())

    def test_repair_before_history_ema_matches_reference(self):
        sampler = self.make_sampler(lengths=(151,))
        sampler.returns[:] = torch.tensor([-3.2, -0.1, 0.8])
        sampler.past_weight[:] = torch.tensor([float("nan"), float("inf"), -float("inf")])
        sampler.sample(1)
        expected = torch.softmax((-25 * sampler.returns).clamp(-80, 80), 0)
        torch.testing.assert_close(sampler.past_weight, 0.001 * expected)
        torch.testing.assert_close(sampler.probabilities(), 0.5 * sampler.uniform + 0.5 * expected)

    def test_excluded_tails_stay_unsampleable_even_with_corrupt_values(self):
        sampler = self.make_sampler(lengths=(203, 17))
        sampler.returns[4] = -float("inf")
        sampler.past_weight[4] = float("inf")
        motion, frame = sampler.sample(10000)
        self.assertEqual(sampler.probabilities()[4].item(), 0)
        self.assertTrue((frame[motion == 0] <= 152).all())
        self.assertTrue((frame[motion == 1] == 0).all())

    def test_safety_counts_survive_resume_and_old_checkpoints_default_to_zero(self):
        sampler = self.make_sampler()
        sampler.update(torch.tensor([0]), torch.tensor([float("nan")]))
        sampler.update(torch.tensor([1]), torch.tensor([-1000.0]))
        state = sampler.state_dict()
        restored = self.make_sampler()
        restored.load_state_dict(state)
        for key, value in state["safety_counts"].items():
            torch.testing.assert_close(restored.state_dict()["safety_counts"][key], value)
        state.pop("safety_counts")
        restored.load_state_dict(state)
        self.assertEqual(restored.metrics()["sampling_safety_nonfinite_returns"], 0)

    def test_opt_out_preserves_unbounded_return_labels_and_checkpoint_format(self):
        original = ReturnSampler(torch.tensor([51]), 50.0, ema=1.0)
        original.update(torch.tensor([0]), torch.tensor([-1000.0]))
        self.assertEqual(original.returns[0].item(), -1000)
        self.assertEqual(set(original.state_dict()), {"returns", "visits", "past_weight", "min_remaining_steps"})


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
