"""Action noise logging has the same distribution-std semantics as GMT-Sonic."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from test_supermimic import fixture
from whole_body_tracking.supermimic.gmt_runner import GmtDepthSuperMimicRunner, GmtSuperMimicRunner
from whole_body_tracking.supermimic.learning.sampling import HierarchicalSampler
from whole_body_tracking.supermimic.runner import SuperMimicRunner
from whole_body_tracking.supermimic.task_config.sampling import HierarchicalSamplingCfg


class NoiseMetricTests(unittest.TestCase):
    def test_std_is_logged_in_csv_tensorboard_and_console_in_both_training_phases(self):
        math, cfg, bank, _ = fixture()
        for noise in (0.0, 0.37):
            with (
                self.subTest(noise=noise),
                tempfile.TemporaryDirectory() as directory,
                contextlib.redirect_stdout(io.StringIO()) as console,
            ):
                runner = object.__new__(SuperMimicRunner)
                runner.math = math
                runner.cfg = replace(
                    cfg, max_iterations=2, world_only_iterations=1, world_diagnostic_interval=0,
                    action_noise=noise, log_interval=1,
                )
                runner.iteration, runner.sim_steps = 0, 0
                runner.env, runner.directory = SimpleNamespace(num_envs=2, device="cpu"), Path(directory)
                runner.replay = Mock()
                runner.bank = bank
                runner.replay.__len__ = Mock(return_value=8)
                runner.collect, runner.save, runner.export = Mock(return_value=0), Mock(), Mock()
                runner.algorithm = SimpleNamespace(
                    set_iteration=Mock(return_value=2e-4),
                    fit_world=Mock(return_value=dict(world_loss=1.0)),
                    improve_policy=Mock(return_value=dict(actor_loss=0.0)),
                )
                runner.learn()
                with (Path(directory) / "metrics.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([row["phase"] for row in rows], ["world_warmup", "policy"])
                self.assertEqual([float(row["mean_noise_std"]) for row in rows], [noise, noise])
                events = EventAccumulator(directory).Reload().Scalars("Policy/mean_noise_std")
                self.assertEqual([event.step for event in events], [1, 2])
                for event in events:
                    self.assertAlmostEqual(event.value, noise)
                self.assertEqual(console.getvalue().count(f"Mean action noise std: {noise:.3g}"), 2)
                protocol = json.loads((Path(directory) / "metrics_protocol.json").read_text())
                self.assertIn("before action clipping", protocol["mean_noise_std"])
                self.assertIn("fixed action_noise", protocol["mean_noise_std"])
                # Match Sonic's distribution.stddev.mean(), regardless of policy means.
                if noise:
                    distribution = torch.distributions.Normal(torch.randn(2, 29) * 5, noise)
                    self.assertAlmostEqual(float(rows[0]["mean_noise_std"]), distribution.stddev.mean().item())

    def test_flat_and_terrain_training_csv_accept_all_real_sampler_metrics_without_duplicate_fields(self):
        math, cfg, bank, _ = fixture()
        sampler = HierarchicalSampler(torch.tensor([501, 1001]), 50, cfg=HierarchicalSamplingCfg())
        sampler_metrics = {f"motion/{name}": value for name, value in sampler.metrics().items()}
        for runner_type in (GmtSuperMimicRunner, GmtDepthSuperMimicRunner):
            with (
                self.subTest(runner=runner_type.__name__),
                tempfile.TemporaryDirectory() as directory,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                runner = object.__new__(runner_type)
                runner.math, runner.bank = math, bank
                runner.cfg = replace(cfg, max_iterations=1, log_interval=1, world_diagnostic_interval=0)
                runner.iteration, runner.sim_steps = 0, 0
                runner.env = SimpleNamespace(num_envs=2, device="cpu", cfg=SimpleNamespace(passive_foot=True))
                runner.directory = Path(directory)
                runner.replay = Mock()
                runner.replay.__len__ = Mock(return_value=8)
                runner.collect, runner.save, runner.export = Mock(return_value=0), Mock(), Mock()
                runner.collection_metrics = sampler_metrics
                runner.algorithm = SimpleNamespace(
                    set_iteration=Mock(return_value=2e-4),
                    fit_world=Mock(return_value=dict(world_loss=1.0)),
                )
                runner.learn()
                with (Path(directory) / "metrics.csv").open() as stream:
                    reader = csv.DictReader(stream)
                    rows = list(reader)
                    self.assertEqual(len(reader.fieldnames), len(set(reader.fieldnames)))
                for key, value in sampler_metrics.items():
                    self.assertAlmostEqual(float(rows[0][key]), value)
                events = EventAccumulator(directory).Reload()
                for key in sampler_metrics:
                    event = events.Scalars(f"Metrics/{key}")[0]
                    self.assertAlmostEqual(event.value, sampler_metrics[key])
                self.assertAlmostEqual(events.Scalars("Policy/mean_noise_std")[0].value, cfg.action_noise)


if __name__ == "__main__":
    unittest.main()
