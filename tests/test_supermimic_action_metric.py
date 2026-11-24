r"""用途：
Empirical actor-output spread before exploration noise and action clipping.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_action_metric.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from test_supermimic import fixture, transition
from whole_body_tracking.supermimic.depth_runner import DepthSuperMimicRunner
from whole_body_tracking.supermimic.metrics import ActionStatistics, TRACKING_METRICS
from whole_body_tracking.supermimic.gmt_runner import GmtDepthSuperMimicRunner, GmtSuperMimicRunner
from whole_body_tracking.supermimic.learning.sampling import HierarchicalSampler
from whole_body_tracking.supermimic.runner import SuperMimicRunner
from whole_body_tracking.supermimic.task_config.sampling import HierarchicalSamplingCfg


class ActionMetricTests(unittest.TestCase):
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
                runner.save, runner.export = Mock(), Mock()
                # The initial replay fill must not leak into either iteration.
                spreads = iter((99.0, 0.0, 2.5))

                def collect(_steps):
                    runner.collection_metrics = {"mean_action_std": next(spreads), "action_abs_mean": 0.75}
                    return 0.0

                runner.collect = collect
                runner.algorithm = SimpleNamespace(
                    set_iteration=Mock(return_value=2e-4),
                    fit_world=Mock(return_value=dict(world_loss=1.0)),
                    improve_policy=Mock(return_value=dict(actor_loss=0.0, imagination_action_abs_mean=7.5)),
                )
                runner.learn()
                with (Path(directory) / "metrics.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([row["phase"] for row in rows], ["world_warmup", "policy"])
                self.assertEqual([float(row["mean_action_std"]) for row in rows], [0.0, 2.5])
                self.assertNotIn("mean_noise_std", rows[0])
                event_log = EventAccumulator(directory).Reload()
                events = event_log.Scalars("Policy/mean_action_std")
                self.assertNotIn("Policy/mean_noise_std", event_log.Tags()["scalars"])
                self.assertEqual([event.step for event in events], [1, 2])
                for event, expected in zip(events, (0.0, 2.5), strict=True):
                    self.assertAlmostEqual(event.value, expected)
                self.assertIn("Mean action std: 0", console.getvalue())
                self.assertIn("Mean action std: 2.5", console.getvalue())
                self.assertNotIn("Mean action noise std", console.getvalue())
                protocol = json.loads((Path(directory) / "metrics_protocol.json").read_text())
                self.assertEqual(protocol["version"], 3)
                self.assertIn("mean_action_std", protocol)
                self.assertNotIn("mean_noise_std", protocol)
                tags = protocol["tags"]
                self.assertEqual(tags["action_abs_mean"], "Policy/action_abs_mean")
                self.assertEqual(tags["imagination_action_abs_mean"], "Imagination/action_abs_mean")
                expected_tags = {tag for key, tag in tags.items() if any(row.get(key) for row in rows)}
                self.assertEqual(set(event_log.Tags()["scalars"]), expected_tags | {"Train/policy_phase"})
                for key, tag in tags.items():
                    recorded = [row for row in rows if row.get(key)]
                    if not recorded:
                        continue
                    actual_events = event_log.Scalars(tag)
                    self.assertEqual([event.step for event in actual_events],
                                     [int(row["iteration"]) for row in recorded])
                    for event, row in zip(actual_events, recorded, strict=True):
                        self.assertAlmostEqual(event.value, float(row[key]), delta=max(1e-6, abs(float(row[key])) * 1e-6))
                self.assertEqual([event.value for event in event_log.Scalars("Policy/action_abs_mean")], [0.75, 0.75])
                self.assertEqual([event.value for event in event_log.Scalars("Imagination/action_abs_mean")], [7.5])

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
                runner.collection_metrics = {**sampler_metrics, "mean_action_std": 1.25}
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
                self.assertAlmostEqual(events.Scalars("Policy/mean_action_std")[0].value, 1.25)
                self.assertNotIn("Policy/mean_noise_std", events.Tags()["scalars"])


class ActionStatisticsTests(unittest.TestCase):
    def test_population_std_merges_environment_and_time_samples(self):
        stats = ActionStatistics()
        # Each step alone has zero spread, but the two steps differ. Averaging
        # per-step standard deviations would incorrectly report zero.
        first = torch.tensor([[0.0, 10.0], [0.0, 10.0]])
        second = torch.tensor([[4.0, 14.0], [4.0, 14.0]])
        stats.update(first)
        stats.update(second)
        self.assertEqual(stats.count, 4)
        self.assertAlmostEqual(stats.mean_std(), 2.0)

    def test_distinct_joint_offsets_are_not_counted_as_action_variation(self):
        stats = ActionStatistics()
        action = torch.tensor([[-10.0, 0.0, 30.0]])
        stats.update(action)
        self.assertEqual(stats.mean_std(), 0.0)  # correction=0 remains finite for one sample
        stats.update(action.expand(10, -1))
        self.assertEqual(stats.mean_std(), 0.0)

    def test_streaming_matches_pooled_reference_with_unequal_batches(self):
        stats = ActionStatistics()
        values = torch.tensor([
            [0.0, 10.0, -5.0], [2.0, 12.0, -1.0], [4.0, 18.0, 5.0],
            [8.0, 20.0, 7.0], [12.0, 30.0, 11.0],
        ], requires_grad=True)
        for chunk in values.split((2, 1, 2)):
            stats.update(chunk)
        expected = values.detach().double().std(dim=0, correction=0).mean().item()
        self.assertAlmostEqual(stats.mean_std(), expected, places=5)
        self.assertAlmostEqual(stats.mean_abs(), values.detach().abs().mean().item(), places=5)
        self.assertIsNone(values.grad)

    def test_large_action_offset_does_not_cancel_small_variance(self):
        stats = ActionStatistics()
        values = 10000.0 + torch.tensor([[0.0, 0.25], [0.25, 0.5], [0.5, 0.75], [0.75, 1.0]])
        stats.update(values[:2])
        stats.update(values[2:])
        self.assertAlmostEqual(stats.mean_std(), values.double().std(dim=0, correction=0).mean().item(), places=5)


class _Scene(dict):
    pass


def collection_fixture(runner_type, actions, noise):
    math, cfg, _, seed = fixture()
    command = SimpleNamespace(
        motion_indices=torch.zeros(2, dtype=torch.long),
        time_steps=torch.zeros(2, dtype=torch.long),
        motion_lengths=torch.tensor([1001]),
        return_sampler=SimpleNamespace(metrics=lambda: {}),
        reference_origin=torch.zeros(2, 7),
    )
    runner = object.__new__(runner_type)
    runner.cfg, runner.math, runner.command, runner.sim_steps = replace(cfg, action_noise=noise), math, command, 0
    runner.obs = dict(state=seed["state"], context=seed["context"])
    runner.bank = SimpleNamespace(frames=lambda *args: (seed["state"][:, None].expand(-1, 11, -1), None))
    runner.history = SimpleNamespace(value=seed["history"], push=Mock())
    runner.algorithm = SimpleNamespace(_collect_action=Mock(side_effect=actions), _observe_transition=Mock())
    runner.motion_stats, runner.replay, runner.episodes = Mock(), Mock(), Mock()
    runner.episodes.metrics.return_value = {}
    env = SimpleNamespace(
        num_envs=2, device="cpu", step_dt=0.02, common_step_counter=0,
        max_episode_length=500, episode_length_buf=torch.zeros(2, dtype=torch.long),
        termination_manager=SimpleNamespace(active_terms=["time_out", "fallen"]),
        supermimic_tracking_metrics={name: torch.zeros(2) for name in TRACKING_METRICS},
        supermimic_reward_terms={}, supermimic_termination_reasons={},
    )
    executed = []

    def step(action):
        executed.append(action.clone())
        env.supermimic_transition = transition(seed["state"], seed["context"])
        env.supermimic_transition["motion"] = command.motion_indices.clone()
        env.supermimic_transition["frame"] = command.time_steps.clone()
        command.time_steps += 1
        env.common_step_counter += 1
        return runner.obs, torch.zeros(2), torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {}

    env.step, runner.env = step, env
    if issubclass(runner_type, DepthSuperMimicRunner):
        runner.obs["depth_map"] = torch.zeros(2, 2 * 15 * 21)
        runner.obs["map_pose"] = torch.zeros(2, 7)
        runner.obs["map_pose"][:, 6] = 1
        runner._odom_reset = torch.zeros(2, dtype=torch.bool)
        runner._odometry_update = Mock(return_value=runner.obs["map_pose"].clone())
        runner.raw_reference = Mock(return_value=seed["state"][:, None].expand(-1, 11, -1))
        env.scene = _Scene(depth_camera=SimpleNamespace(frame=torch.zeros(2)))
        env.scene.terrain = SimpleNamespace(terrain_levels=torch.zeros(2))
        env.supermimic_depth_cache = {"step": torch.zeros(2)}
    return runner, executed


class CollectedActionMetricTests(unittest.TestCase):
    def test_flat_and_depth_measure_raw_actor_output_before_noise_and_clamp_and_reset_each_collection(self):
        joint_offsets = torch.arange(29).float()[None] * 100
        first = joint_offsets + torch.tensor([[0.0], [2.0]])
        second = joint_offsets + torch.tensor([[4.0], [6.0]])
        third = (joint_offsets + 42).expand(2, -1)
        expected = torch.cat((first, second)).std(dim=0, correction=0).mean().item()
        for runner_type in (SuperMimicRunner, DepthSuperMimicRunner):
            for noise in (0.0, 50.0):
                with self.subTest(runner=runner_type.__name__, noise=noise):
                    runner, executed = collection_fixture(runner_type, [first, second, third], noise)
                    with (
                        patch("torch.randn_like", side_effect=torch.ones_like),
                        patch("whole_body_tracking.tasks.supermimic.terrain_mdp.current_terrain_ids", return_value=torch.zeros(2, dtype=torch.long)),
                    ):
                        runner.collect(2)
                        self.assertAlmostEqual(runner.collection_metrics["mean_action_std"], expected, places=5)
                        self.assertAlmostEqual(runner.collection_metrics["action_abs_mean"],
                                               torch.cat((first, second)).abs().mean().item(), places=5)
                        self.assertNotIn("mean_noise_std", runner.collection_metrics)
                        for observed, raw in zip(executed, (first, second), strict=True):
                            torch.testing.assert_close(observed, (raw + noise).clamp(-20, 20))
                        executed_std = torch.cat(executed).std(dim=0, correction=0).mean().item()
                        self.assertNotAlmostEqual(executed_std, expected, places=2)
                        runner.collect(1)
                        self.assertEqual(runner.collection_metrics["mean_action_std"], 0.0)
                        self.assertAlmostEqual(runner.collection_metrics["action_abs_mean"],
                                               third.abs().mean().item(), places=5)


if __name__ == "__main__":
    unittest.main()
