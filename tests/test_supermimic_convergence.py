"""Prevent early stopping on sparse, drifting or incomplete experiment evidence."""

import unittest

from whole_body_tracking.supermimic.convergence import assess_convergence


class ConvergenceTest(unittest.TestCase):
    def setUp(self):
        self.protocol = dict(
            min_policy_updates=5000,
            evaluation_stable_intervals=3,
            evaluation_interval_iterations=2000,
            evaluation_return_absolute_change_max=0.01,
            success_rate_absolute_change_max=0.01,
            training_window_iterations=1000,
            training_mean_relative_change_max=0.01,
            quality_reference_return=0.8,
        )
        self.evaluations = [
            dict(iteration=i, mean_normalized_return=r, success_rate=0.99)
            for i, r in zip((2000, 4000, 6000, 8000), (0.801, 0.804, 0.803, 0.805), strict=True)
        ]
        self.rewards = {i: 0.08 + (i % 2) * 0.001 for i in range(6001, 8001)}

    def check(self, evaluations=None, rewards=None):
        return assess_convergence(
            self.evaluations if evaluations is None else evaluations,
            self.rewards if rewards is None else rewards,
            self.protocol,
        )

    def test_repeated_full_evaluations_and_stable_windows(self):
        self.assertTrue(self.check()["plateau"])

    def test_gradual_drift_is_not_a_plateau(self):
        for row, value in zip(self.evaluations, (0.780, 0.786, 0.792, 0.798), strict=True):
            row["mean_normalized_return"] = value
        self.assertFalse(self.check()["plateau"])

    def test_missing_iteration_or_evaluation_cannot_prove_convergence(self):
        self.assertFalse(self.check(self.evaluations[1:])["plateau"])
        del self.rewards[7000]
        self.assertFalse(self.check()["plateau"])

    def test_training_drift_is_not_hidden_by_stable_evaluation(self):
        self.rewards.update({i: 0.09 for i in range(7001, 8001)})
        self.assertFalse(self.check()["plateau"])

    def test_low_return_plateau_is_distinguished_from_quality(self):
        for row in self.evaluations:
            row["mean_normalized_return"] -= 0.2
        result = self.check()
        self.assertTrue(result["plateau"])
        self.assertFalse(result["quality_reference_met"])

    def test_nonfinite_metrics_are_rejected(self):
        self.evaluations[-1]["mean_normalized_return"] = float("nan")
        with self.assertRaises(ValueError):
            self.check()

    def test_early_stability_does_not_bypass_minimum_updates(self):
        early = [dict(row, iteration=row["iteration"] // 2) for row in self.evaluations]
        protocol = dict(self.protocol, evaluation_interval_iterations=1000)
        result = assess_convergence(early, {i: 0.08 for i in range(2001, 4001)}, protocol)
        self.assertFalse(result["checks"]["minimum_policy_updates"])
        self.assertTrue(result["checks"]["evaluation_return_stable"])
        self.assertFalse(result["plateau"])


if __name__ == "__main__":
    unittest.main()
