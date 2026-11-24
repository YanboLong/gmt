r"""用途：
Distribution, episode accounting and resume tests for the GMT motion sampler.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_hierarchical_sampling.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

from dataclasses import replace
import io
from contextlib import redirect_stdout
import unittest

import torch

from whole_body_tracking.supermimic.learning.sampling import HierarchicalSampler, ReturnSampler
from whole_body_tracking.supermimic.task_config.sampling import HierarchicalSamplingCfg


class HierarchicalSamplingTests(unittest.TestCase):
    def sampler(self, lengths=(501, 1001), **options):
        cfg = options.pop("cfg", HierarchicalSamplingCfg(warmup_s=0, ramp_s=0))
        sampler = HierarchicalSampler(torch.tensor(lengths), 50, cfg=cfg, min_remaining_steps=50, **options)
        sampler.advance()
        return sampler

    def update(self, sampler, *, motions=(0,), starts=(0,), lengths=(201,), failed=(False,), returns=(0.8,), error=0.1):
        motions, starts, lengths = (torch.tensor(x) for x in (motions, starts, lengths))
        slots = (int(lengths.max()) + sampler.bin_steps - 1) // sampler.bin_steps + 1
        ids = sampler.bins(motions, starts)[:, None] + torch.arange(slots)[None, :]
        last = sampler.offsets[motions + 1] - 1
        ids = torch.minimum(ids, last[:, None])
        first = sampler.bin_start[ids]
        count = (torch.minimum(first + sampler.bin_steps, (starts + lengths)[:, None])
                 - torch.maximum(first, starts[:, None])).clamp_min(0).float()
        expected = sampler.bins(motions, starts)[:, None] + torch.arange(slots)[None, :]
        count *= ids == expected
        sampler.update_episodes(motions, starts, lengths, torch.tensor(failed), torch.tensor(returns),
                                ids, count * error, count, 500)

    def test_duration_prior_is_independent_of_bin_count_and_reward(self):
        sampler = self.sampler(lengths=(153, 5001))
        expected = torch.tensor([153., 5001.]) / 5154
        torch.testing.assert_close(sampler.motion_probabilities(), expected)
        sampler.returns[0] = -1e30
        sampler.returns[-1] = 1e30
        sampler.visits.fill_(10000)
        probability = sampler.probabilities()
        actual = torch.zeros(2).scatter_add_(0, sampler.motion_ids, probability)
        torch.testing.assert_close(actual, expected)
        # Explicit first-stage samples follow duration, even though each clip
        # contributes a different number of candidate reset bins.
        torch.manual_seed(8)
        motion, _ = sampler.sample(80000)
        torch.testing.assert_close(torch.bincount(motion).float() / len(motion), expected, atol=.003, rtol=0)

    def test_clip_multiplier_uses_physical_error_survival_and_reliability(self):
        sampler = self.sampler(lengths=(1001, 1001, 1001))
        sampler.motion_tracking_error[:] = torch.tensor([.1, .2, 1.])
        sampler.motion_tracking_steps[:] = torch.tensor([2000., 2000., 1999.])
        sampler.motion_survival_ratio.fill_(1)
        expected = torch.tensor([1., 4., 1.]) / 6 * .98 + torch.ones(3) / 3 * .02
        torch.testing.assert_close(sampler.motion_probabilities(), expected)
        # Reducing achieved/achievable survival changes physical difficulty,
        # without changing returns or the reward scale.
        sampler.motion_survival_ratio[0] = 0
        equal = torch.full((3,), 1 / 3)
        torch.testing.assert_close(sampler.motion_probabilities(), equal)

    def test_clip_multiplier_and_conditional_probability_bounds(self):
        sampler = self.sampler(lengths=(10001, 401, 2))
        sampler.bin_tracking_steps.fill_(400)
        sampler.bin_tracking_error[:] = torch.logspace(-7, 0, len(sampler.motion_ids))
        sampler.bin_total_counts.fill_(30)
        sampler.bin_failed_counts[::3] = 30
        p = sampler.conditional_probabilities()
        _, hard = sampler._bin_terms()
        base = sampler.eligible / sampler.eligible_per_motion[sampler.motion_ids]
        lower = torch.where(hard, .02, .33) * base
        self.assertTrue((p >= lower - 1e-7).all())
        self.assertTrue((p <= 3 * base + 1e-7).all())
        torch.testing.assert_close(sampler._sum_by_motion(p), torch.ones(3))
        self.assertTrue((p[~sampler.eligible] == 0).all())

    def test_long_failures_downweight_only_after_enough_observations(self):
        sampler = self.sampler(lengths=(501,))
        sampler.bin_total_counts.fill_(19)
        sampler.bin_failed_counts[2] = 19
        before = sampler.conditional_probabilities()
        torch.testing.assert_close(before, torch.full_like(before, .2))
        sampler.bin_total_counts[2] = 20
        sampler.bin_failed_counts[2] = 20
        after = sampler.conditional_probabilities()
        self.assertLess(after[2].item(), before[2].item())
        self.assertGreater(after[0].item(), before[0].item())

    def test_tail_mask_short_clip_and_random_partial_bin(self):
        sampler = self.sampler(lengths=(2, 17, 203, 153))
        torch.manual_seed(9)
        motion, frame = sampler.sample(150000)
        required = torch.minimum(sampler.lengths[motion] - 1, torch.tensor(50))
        self.assertTrue((sampler.lengths[motion] - 1 - frame >= required).all())
        self.assertTrue((frame[motion < 2] == 0).all())
        tail = frame[(motion == 3) & (frame >= 100)]
        self.assertEqual(tail.unique().tolist(), [100, 101, 102])
        torch.testing.assert_close(torch.bincount(tail - 100).float() / len(tail), torch.full((3,), 1/3), atol=.02, rtol=0)
        # The excluded 200..201 starts of the 203-frame clip get no mass.
        self.assertEqual(sampler.probabilities()[sampler.offsets[2] + 2].item(), 0)

    def test_error_statistics_discard_failed_episode_and_failure_belongs_to_end_bin(self):
        sampler = self.sampler(lengths=(1001,))
        self.update(sampler, motions=(0, 0), starts=(50, 10), lengths=(201, 20),
                    failed=(False, True), returns=(.8, .1), error=.2)
        torch.testing.assert_close(sampler.bin_tracking_steps[:3], torch.tensor([50., 100., 51.]))
        torch.testing.assert_close(sampler.bin_tracking_error[:3], torch.full((3,), .2))
        torch.testing.assert_close(sampler.bin_total_counts[:3], torch.tensor([2., 1., 1.]))
        torch.testing.assert_close(sampler.bin_failed_counts[:3], torch.tensor([1., 0., 0.]))
        self.assertEqual(sampler.motion_tracking_steps.item(), 201)
        torch.testing.assert_close(sampler.motion_tracking_error, torch.tensor([.2]))
        expected_survival = ((201 / 500) + (20 / 500)) / 2 * .05
        self.assertAlmostEqual(sampler.motion_survival_ratio.item(), expected_survival)

    def test_success_at_clip_end_is_full_survival_and_clamped_slots_are_not_recounted(self):
        sampler = self.sampler(lengths=(153,))
        self.update(sampler, starts=(100,), lengths=(52,))
        self.assertAlmostEqual(sampler.motion_survival_ratio.item(), .05)
        torch.testing.assert_close(sampler.bin_total_counts, torch.tensor([0., 1.]))
        torch.testing.assert_close(sampler.bin_tracking_steps, torch.tensor([0., 52.]))

    def test_metrics_omit_unobserved_estimates_and_do_not_mutate_sampler_or_draws(self):
        sampler = self.sampler(lengths=(1001, 1001))
        empty = sampler.metrics()
        for key in ("sampling_tracking_error_mean", "sampling_tracking_error_max",
                    "sampling_survival_ema_visited_mean", "sampling_survival_ratio"):
            self.assertNotIn(key, empty)
        self.update(sampler, lengths=(500,), error=.25)
        early = sampler.metrics()
        self.assertNotIn("sampling_tracking_error_mean", early)
        # One completed full-length episode moves its clip's internal survival
        # EMA from zero to .05; the unvisited clip must not halve that estimate.
        self.assertAlmostEqual(early["sampling_survival_ema_visited_mean"], .05)
        self.assertNotIn("sampling_survival_ratio", early)
        sampler.motion_tracking_steps[0] = sampler.cfg.tracking_min_steps
        sampler.motion_tracking_error[1] = float("nan")
        fields = (*sampler._bin_fields, *sampler._motion_fields)
        before = {name: getattr(sampler, name).clone() for name in fields}
        counters = {name: value.clone() for name, value in sampler._safety_counts.items()}
        probability = sampler.probabilities().clone()
        rng = torch.get_rng_state().clone()
        metrics = sampler.metrics()
        self.assertAlmostEqual(metrics["sampling_tracking_error_mean"], .25)
        self.assertAlmostEqual(metrics["sampling_tracking_error_max"], .25)
        self.assertEqual(metrics["sampling_reliable_motion_fraction"], .5)
        for name, value in before.items():
            torch.testing.assert_close(getattr(sampler, name), value, equal_nan=True)
        for name, value in counters.items():
            torch.testing.assert_close(sampler._safety_counts[name], value)
        torch.testing.assert_close(sampler.probabilities(), probability)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_warmup_and_ramp_are_control_time_not_number_of_environments(self):
        sampler = self.sampler(cfg=HierarchicalSamplingCfg(warmup_s=2, ramp_s=4))
        self.update(sampler)
        self.assertEqual(sampler.bin_tracking_steps.sum().item(), 0)
        self.assertEqual(sampler.bin_total_counts.sum().item(), 0)
        self.assertGreater(sampler.motion_survival_ratio.sum().item(), 0)
        sampler.advance(199)
        self.assertEqual(sampler.progress, .5)
        self.update(sampler)
        self.assertGreater(sampler.bin_tracking_steps.sum().item(), 0)
        sampler.advance(100)
        self.assertEqual(sampler.progress, 1)

    def test_new_checkpoint_restores_statistics_progress_and_draws(self):
        sampler = self.sampler()
        self.update(sampler)
        sampler.advance(501)
        restored = self.sampler()
        restored.load_state_dict(sampler.state_dict())
        for name in (*sampler._bin_fields, *sampler._motion_fields):
            torch.testing.assert_close(getattr(restored, name), getattr(sampler, name))
        self.assertEqual(restored.sim_steps, sampler.sim_steps)
        torch.manual_seed(7)
        expected = sampler.sample(1000)
        torch.manual_seed(7)
        actual = restored.sample(1000)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        self.assertEqual(restored.metrics(), sampler.metrics())

    def test_legacy_checkpoint_starts_new_stats_and_sampler_warmup(self):
        sampler = self.sampler()
        self.update(sampler)
        old = ReturnSampler(sampler.lengths, 50, min_remaining_steps=50)
        old.returns.fill_(-2)
        with redirect_stdout(io.StringIO()) as output:
            sampler.load_state_dict(old.state_dict())
        self.assertIn("Migrated return sampler", output.getvalue())
        self.assertEqual(sampler.sim_steps, 0)
        for name in (*sampler._bin_fields, *sampler._motion_fields):
            self.assertEqual(getattr(sampler, name).sum().item(), 0)

    def test_resume_rejects_changed_bins_prior_or_minimum(self):
        sampler = self.sampler()
        for other in (self.sampler(cfg=replace(sampler.cfg, bin_duration_s=1)),
                      self.sampler(motion_weights=torch.tensor([.5, .5]))):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                other.load_state_dict(sampler.state_dict())
        changed = HierarchicalSampler(sampler.lengths, 50, cfg=sampler.cfg, min_remaining_steps=100)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            changed.load_state_dict(sampler.state_dict())

    def test_nonfinite_statistics_cannot_poison_draws(self):
        sampler = self.sampler(lengths=(1001, 1001))
        self.update(sampler, returns=(float("nan"),), error=float("nan"))
        sampler.motion_tracking_error[1] = float("inf")
        sampler.bin_failed_counts[2] = float("nan")
        state = sampler.state_dict()
        restored = self.sampler(lengths=(1001, 1001))
        restored.load_state_dict(state)
        first_counts = {name: value.clone() for name, value in restored._safety_counts.items()}
        restored.load_state_dict(state)
        for name, value in first_counts.items():
            torch.testing.assert_close(restored._safety_counts[name], value)
        p = restored.probabilities()
        self.assertTrue(torch.isfinite(p).all())
        self.assertTrue((p >= 0).all())
        torch.testing.assert_close(p.sum(), torch.tensor(1.))
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in restored.metrics().values()))
        self.assertGreater(restored.metrics()["sampling_safety_nonfinite_statistics"], 0)
        restored.sample(100)

    def test_config_rejects_invalid_bounds_and_statistics_controls(self):
        for changes in ({"difficulty_max_mult": .9}, {"bin_min_mult": 1.1}, {"bin_hard_min_mult": .4},
                        {"bin_duration_s": 0}, {"tracking_bin_min_steps": 0}, {"warmup_s": float("nan")},
                        {"kernel_size": 1.5}, {"kernel_size": 3.0}, {"count_decay": 1.1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.sampler(cfg=replace(HierarchicalSamplingCfg(), **changes))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_cuda_wide_library_statistics_bounds_draws_and_restore(self):
        device = torch.device("cuda")
        torch.manual_seed(53)
        lengths = torch.randint(100, 1100, (5000,), device=device)
        cfg = HierarchicalSamplingCfg(warmup_s=0, ramp_s=0)
        sampler = HierarchicalSampler(lengths, 50, cfg=cfg, min_remaining_steps=50)
        sampler.advance(100000)
        sampler.bin_tracking_error.uniform_(.01, .3)
        sampler.bin_tracking_steps.fill_(500)
        sampler.bin_total_counts.fill_(50)
        sampler.bin_failed_counts.uniform_(0, 50)
        sampler.bin_failed_counts[::10] = 50
        sampler.motion_tracking_error.uniform_(.01, .3)
        sampler.motion_tracking_steps.fill_(5000)
        sampler.motion_survival_ratio.uniform_(.4, 1)
        motions = torch.arange(200, device=device)
        starts = torch.zeros_like(motions)
        duration = (lengths[motions] - 1).clamp_max(150)
        ids = sampler.offsets[motions, None] + torch.arange(3, device=device)[None, :]
        expected = ids.clone()
        ids = torch.minimum(ids, (sampler.offsets[motions + 1] - 1)[:, None])
        count = (duration[:, None] - sampler.bin_start[ids]).clamp(0, sampler.bin_steps).float()
        count *= ids == expected
        failures = motions.remainder(3) == 0
        sampler.update_episodes(motions, starts, duration, failures, torch.full((200,), .8, device=device),
                                ids, count * .2, count, 500)
        self.assertTrue(torch.isfinite(sampler.bin_tracking_error).all())
        self.assertTrue((sampler.motion_tracking_steps[motions[~failures]] > 5000).all())
        torch.testing.assert_close(sampler.motion_tracking_steps[motions[failures]],
                                   torch.full_like(motions[failures], 5000, dtype=torch.float32))
        probability = sampler.probabilities()
        self.assertTrue(torch.isfinite(probability).all())
        torch.testing.assert_close(probability.sum(), probability.new_tensor(1.))
        conditional = sampler.conditional_probabilities()
        uniform = sampler.eligible / sampler.eligible_per_motion[sampler.motion_ids]
        _, hard = sampler._bin_terms()
        lower = torch.where(hard, .02, .33) * uniform
        self.assertTrue((conditional >= lower - 1e-6).all())
        self.assertTrue((conditional <= 3 * uniform + 1e-6).all())
        torch.testing.assert_close(sampler._sum_by_motion(conditional), torch.ones(5000, device=device))
        motion, frame = sampler.sample(20000)
        self.assertTrue((lengths[motion] - 1 - frame >= 50).all())
        sampled_bins = sampler.bins(motion, frame)
        self.assertTrue((frame >= sampler.bin_start[sampled_bins]).all())
        self.assertTrue((frame < sampler.bin_end[sampled_bins]).all())
        self.assertGreater(motion.unique().numel(), 1000)
        restored = HierarchicalSampler(lengths, 50, cfg=cfg, min_remaining_steps=50)
        restored.load_state_dict(sampler.state_dict())
        torch.testing.assert_close(restored.probabilities(), probability)
        state = torch.cuda.get_rng_state()
        expected_draw = sampler.sample(4096)
        torch.cuda.set_rng_state(state)
        actual_draw = restored.sample(4096)
        for actual, expected in zip(actual_draw, expected_draw):
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
