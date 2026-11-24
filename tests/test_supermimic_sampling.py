r"""用途：
Regression tests for reset probability concentrating on one/two-step clip tails.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_sampling.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

SPEC = importlib.util.spec_from_file_location(
    "supermimic_sampling",
    Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/supermimic/sampling.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
ReturnSampler = MODULE.ReturnSampler


class RemainingDurationTests(unittest.TestCase):
    def test_tail_is_masked_in_uniform_hard_and_past_mixtures(self):
        sampler = ReturnSampler(torch.tensor([203, 51]), 50.0, min_remaining_steps=50)
        sampler.returns[4] = -100  # Last bin of the 203-frame clip: only two transitions remain.
        sampler.past_weight.zero_()
        sampler.past_weight[4] = 1
        probability = sampler.probabilities()
        self.assertEqual(probability[4].item(), 0)
        torch.testing.assert_close(probability.sum(), torch.tensor(1.0))
        self.assertTrue(torch.isfinite(probability).all())
        torch.manual_seed(42)
        motion, frame = sampler.sample(20000)
        self.assertTrue((sampler.lengths[motion] - 1 - frame >= 50).all())
        self.assertEqual(sampler.metrics()["sampling_short_tail_prob"], 0)

    def test_partial_bin_draws_uniformly_from_valid_range_without_clamping(self):
        sampler = ReturnSampler(torch.tensor([203]), 50.0, min_remaining_steps=50)
        probability = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0])
        with patch.object(sampler, "probabilities", return_value=probability):
            torch.manual_seed(42)
            motion, frame = sampler.sample(30000)
        self.assertEqual(frame.unique().tolist(), [150, 151, 152])
        histogram = torch.bincount(frame - 150).float() / len(frame)
        torch.testing.assert_close(histogram, torch.full((3,), 1 / 3), rtol=0, atol=0.01)
        self.assertTrue((sampler.bins(motion, frame) == 3).all())

    def test_short_clips_start_at_zero_and_keep_real_available_duration(self):
        sampler = ReturnSampler(torch.tensor([2, 17, 50, 51]), 50.0, min_remaining_steps=50)
        torch.manual_seed(1)
        motion, frame = sampler.sample(20000)
        self.assertEqual(motion.unique().tolist(), [0, 1, 2, 3])
        self.assertEqual(frame.unique().tolist(), [0])
        self.assertAlmostEqual(sampler.metrics()["sampling_short_tail_prob"], 0.25)
        self.assertAlmostEqual(sampler.metrics()["sampling_remaining_steps_mean"], (1 + 16 + 49 + 50) / 4)

    def test_legacy_checkpoint_migrates_only_changed_intervals(self):
        previous = ReturnSampler(torch.tensor([203, 151]), 50.0)
        previous.returns.copy_(torch.linspace(0.1, 0.8, 8))
        previous.visits.fill_(9)
        previous.returns[4] = -2
        previous.past_weight.zero_()
        previous.past_weight[4] = 1
        legacy = previous.state_dict()
        legacy.pop("min_remaining_steps")
        sampler = ReturnSampler(previous.lengths, 50.0, min_remaining_steps=50)
        sampler.load_state_dict(legacy)
        # Original bins/offsets remain intact: unaffected return labels still refer to the same motion.
        torch.testing.assert_close(sampler.offsets, previous.offsets)
        changed = torch.tensor([3, 4, 7])
        unchanged = torch.tensor([0, 1, 2, 5, 6])
        torch.testing.assert_close(sampler.returns[changed], torch.zeros(3))
        torch.testing.assert_close(sampler.visits[changed], torch.zeros(3))
        torch.testing.assert_close(sampler.returns[unchanged], previous.returns[unchanged])
        torch.testing.assert_close(sampler.visits[unchanged], previous.visits[unchanged])
        self.assertEqual(sampler.probabilities()[4].item(), 0)
        self.assertTrue(torch.isfinite(sampler.probabilities()).all())

    def test_resume_same_duration_keeps_learned_statistics(self):
        sampler = ReturnSampler(torch.tensor([203, 150]), 50.0, min_remaining_steps=50)
        sampler.update(torch.tensor([0, 2, 3, 5]), torch.tensor([0.1, 0.6, 0.8, 0.5]))
        sampler.sample(10)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sampler.pt"
            torch.save(sampler.state_dict(), path)
            restored = ReturnSampler(sampler.lengths, 50.0, min_remaining_steps=50)
            restored.load_state_dict(torch.load(path, weights_only=True))
        torch.testing.assert_close(restored.returns, sampler.returns)
        torch.testing.assert_close(restored.visits, sampler.visits)
        torch.testing.assert_close(restored.probabilities(), sampler.probabilities())

    def test_same_bounds_do_not_clear_statistics_when_changing_duration(self):
        sampler = ReturnSampler(torch.tensor([17]), 50.0, min_remaining_steps=50)
        sampler.update(torch.tensor([0]), torch.tensor([0.8]))
        restored = ReturnSampler(sampler.lengths, 50.0, min_remaining_steps=100)
        restored.load_state_dict(sampler.state_dict())
        torch.testing.assert_close(restored.returns, sampler.returns)
        torch.testing.assert_close(restored.visits, sampler.visits)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
