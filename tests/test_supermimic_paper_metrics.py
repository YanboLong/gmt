r"""用途：
Paper metric semantics: fixed episode horizon and online state prediction error.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_paper_metrics.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import contextlib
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
from test_supermimic import fixture, transition
from whole_body_tracking.supermimic.learning.algorithm import SuperMimic
from whole_body_tracking.supermimic.metrics import TRACKING_METRICS
from whole_body_tracking.supermimic.learning.replay import ReplayBuffer
from whole_body_tracking.supermimic.runner import EpisodeStatistics, SuperMimicRunner


class PaperMetricsTests(unittest.TestCase):
    def test_early_failure_keeps_full_denominator_and_episode_mean_is_equal_weighted(self):
        stats = EpisodeStatistics(2, "cpu")
        for step in range(100):
            # Episode 0 fails after 100 / 500 steps; episode 1 completes all 100.
            stats.update(
                torch.tensor([0.08, 0.08]),
                torch.tensor([step == 99, False]),
                torch.tensor([False, step == 99]),
                {},
                remaining_steps=torch.tensor([500 - step, 100 - step]),
            )
        metrics = stats.metrics()
        self.assertAlmostEqual(metrics["episode_normalized_return"], (0.16 + 0.8) / 2, places=5)
        self.assertEqual(metrics["mean_episode_planned_length"], 300)
        self.assertEqual(metrics["mean_episode_length"], 100)
        # A fresh episode must take a fresh horizon; negative penalties stay negative.
        stats.update(
            torch.tensor([-0.1, 0.0]),
            torch.tensor([True, False]),
            torch.zeros(2, dtype=torch.bool),
            {},
            remaining_steps=torch.tensor([2, 50]),
        )
        self.assertAlmostEqual(stats.completed["normalized_return"][-1], -0.5)

    def test_collect_captures_clip_and_timeout_horizons_before_auto_reset(self):
        math, cfg, _, seed = fixture()
        command = SimpleNamespace(
            motion_indices=torch.tensor([0, 1]),
            time_steps=torch.tensor([80, 195]),
            motion_lengths=torch.tensor([101, 201]),
            return_sampler=SimpleNamespace(metrics=lambda: {}),
        )
        runner = object.__new__(SuperMimicRunner)
        runner.cfg, runner.math, runner.command, runner.sim_steps = cfg, math, command, 0
        runner.obs = dict(state=seed["state"], context=seed["context"])
        runner.bank = SimpleNamespace(frames=lambda *args: (seed["state"][:, None].expand(-1, 11, -1), None))
        runner.history = SimpleNamespace(value=seed["history"], push=Mock())
        runner.algorithm = SimpleNamespace(
            _collect_action=Mock(return_value=torch.zeros(2, 29)),
            _observe_transition=Mock(),
        )
        runner.motion_stats, runner.replay = Mock(), Mock()
        runner.episodes = EpisodeStatistics(2, "cpu")
        env = SimpleNamespace(
            num_envs=2,
            max_episode_length=10,
            episode_length_buf=torch.zeros(2, dtype=torch.long),
            termination_manager=SimpleNamespace(active_terms=["time_out", "fallen"]),
            supermimic_tracking_metrics={name: torch.zeros(2) for name in TRACKING_METRICS},
            supermimic_reward_terms={},
            supermimic_termination_reasons={},
        )

        def step(action):
            env.supermimic_transition = transition(seed["state"], seed["context"], done=True)
            env.supermimic_transition["motion"] = command.motion_indices.clone()
            env.supermimic_transition["frame"] = command.time_steps.clone()
            command.motion_indices[:] = torch.tensor([1, 0])
            command.time_steps.zero_()  # new motion must not replace the finished episode's denominator
            return (
                runner.obs,
                torch.full((2,), 0.1),
                torch.ones(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                {},
            )

        env.step, runner.env = step, env
        runner.collect(1)
        self.assertEqual(list(runner.episodes.completed["planned_length"]), [10, 5])
        self.assertAlmostEqual(runner.collection_metrics["episode_normalized_return"], 0.15)

    def test_latest_windows_wrap_ring_keep_terminal_step_and_do_not_consume_rng(self):
        _, _, _, seed = fixture()
        replay = ReplayBuffer(3, 2)
        for frame in range(5):
            row = transition(seed["state"], seed["context"], value=frame)
            row["terminated"][0] = frame == 3
            replay.append(**row)
        rng = torch.get_rng_state().clone()
        batch = replay.latest_windows(2, 3, "cpu", env_offset=1)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        torch.testing.assert_close(batch["frame"], torch.tensor([[2, 3, 4], [2, 3, 4]]))
        torch.testing.assert_close(batch["valid"], torch.tensor([[True, True, True], [True, True, False]]))

    def test_online_prediction_uses_fixed_scales_autoregression_and_valid_endpoints(self):
        math, cfg, _, seed = fixture()
        algorithm, replay = SuperMimic(math, cfg), ReplayBuffer(4, 2)
        for step in range(2):
            row = transition(seed["state"], seed["context"])
            row["state"][:, 58] = 0.05 * step
            row["next_state"][:, 58] = 0.05 * (step + 1)
            row["terminated"][0] = step == 0
            if step == 1:
                row["next_state"][0, 58] = 1000  # after reset: must not enter the 2-step measurement
            replay.append(**row)
        batch = replay.latest_windows(2, 2, "cpu")
        rng = torch.get_rng_state().clone()
        values = algorithm.prediction_metrics(batch)
        self.assertAlmostEqual(values["world_prediction_nse_first"], 1 / 70, places=6)
        self.assertAlmostEqual(values["world_prediction_nse_last"], 4 / 70, places=6)
        self.assertEqual(values["world_prediction_windows"], 1)
        algorithm.world.output_norm.var.mul_(100)
        self.assertEqual(algorithm.prediction_metrics(batch), values)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        self.assertTrue(all(p.grad is None for p in algorithm.world.parameters()))
        batch["valid"][:, -1] = False
        missing = algorithm.prediction_metrics(batch)
        self.assertNotIn("world_prediction_nse_last", missing)
        self.assertEqual(missing["world_prediction_windows"], 0)

    def test_loss_logs_time_sums_without_changing_optimizer_loss(self):
        math, cfg, bank, seed = fixture()
        algorithm, replay = SuperMimic(math, cfg), ReplayBuffer(64, 2)
        for frame in range(20):
            replay.append(**transition(seed["state"], seed["context"], value=frame))
        world = algorithm.fit_world(replay)
        self.assertAlmostEqual(world["world_loss"], cfg.world_window * world["world_loss_per_step"])
        policy = algorithm.improve_policy(replay, bank)
        self.assertAlmostEqual(policy["critic_loss"], cfg.horizon * policy["critic_loss_per_step"], places=5)

    def test_training_loop_publishes_protocol_and_distinct_tensorboard_tags(self):
        math, cfg, bank, _ = fixture()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            runner = object.__new__(SuperMimicRunner)
            runner.math = math
            runner.cfg = replace(cfg, max_iterations=1, world_only_iterations=0, world_diagnostic_interval=1)
            runner.iteration, runner.sim_steps = 0, 0
            runner.env, runner.directory = SimpleNamespace(num_envs=2, device="cpu"), Path(directory)
            runner.replay, runner.bank = Mock(), bank
            runner.replay.__len__ = Mock(return_value=8)
            runner.collect, runner.save, runner.export = Mock(return_value=0), Mock(), Mock()
            runner.algorithm = SimpleNamespace(
                set_iteration=Mock(return_value=2e-4),
                fit_world=Mock(return_value=dict(world_loss=2.0, world_error_first=4.0, world_error_last=5.0)),
                improve_policy=Mock(return_value=dict(actor_loss=0)),
                prediction_metrics=Mock(
                    return_value=dict(
                        world_prediction_nse_first=0.1, world_prediction_nse_last=0.2, world_prediction_windows=2
                    )
                ),
            )
            runner.learn()
            protocol = json.loads((Path(directory) / "metrics_protocol.json").read_text())
            self.assertIn("does not disclose", protocol["world_prediction_scale_source"])
            runner.algorithm.prediction_metrics.assert_called_once()
            events = EventAccumulator(directory).Reload()
            self.assertAlmostEqual(events.Scalars("WorldModel/online_prediction_nse_2step")[0].value, 0.2)
            self.assertEqual(events.Scalars("WorldModel/train_scaled_mse_2step")[0].value, 5.0)
            self.assertNotIn("WorldModel/train_nse_2step", events.Tags()["scalars"])
            self.assertEqual(events.Scalars("Train/imagined_steps")[0].value, cfg.horizon * cfg.imagination_batch_size)

    def test_checkpoint_without_new_diagnostic_settings_can_resume(self):
        math, cfg, bank, _ = fixture()
        runner = object.__new__(SuperMimicRunner)
        runner.math, runner.cfg, runner.bank, runner.contract = math, cfg, bank, {}
        runner.command = SimpleNamespace(
            motion_files=["synthetic.npz"], motion_lengths=bank.lengths, return_sampler=Mock()
        )
        runner.algorithm, runner.history = Mock(), SimpleNamespace(value=torch.ones(1))
        saved = cfg.to_dict()
        saved.pop("world_diagnostic_interval")
        saved.pop("world_diagnostic_envs")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pt"
            torch.save(
                dict(
                    format_version=2,
                    config=saved,
                    contract={},
                    motion_files=runner.command.motion_files,
                    motion_lengths=bank.lengths,
                    motion_velocity_modes=bank.velocity_modes,
                    algorithm={},
                    sampler={},
                    iteration=42,
                    sim_steps=123,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=[],
                ),
                path,
            )
            runner.load(path)
        self.assertEqual((runner.iteration, runner.sim_steps), (42, 123))
        self.assertIsNone(runner.obs)
        self.assertIsNone(runner.history.value)


if __name__ == "__main__":
    unittest.main()
