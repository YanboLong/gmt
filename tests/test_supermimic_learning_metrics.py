r"""用途：
Learning diagnostics use the same samples and model snapshot as their labels.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_learning_metrics.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_supermimic import fixture, transition
from test_supermimic_depth_algorithm import fixture as depth_fixture
from test_supermimic_depth_algorithm import module as depth_module
from test_supermimic_gmt_algorithm import algorithm_fixture as gmt_fixture

from whole_body_tracking.supermimic.learning.algorithm import SuperMimic
from whole_body_tracking.supermimic.learning.replay import ReplayBuffer


class LearningMetricsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)

    def test_critic_predictions_and_targets_share_updated_normalizer_and_imagined_action_label(self):
        for depth in (False, True):
            with self.subTest(depth=depth):
                algorithm, replay, bank = gmt_fixture(depth)
                captured = {}
                normalize = algorithm._critic_normalize
                returns = algorithm._lambda_returns
                imagine = algorithm.imagine

                def record_normalize(features):
                    with torch.no_grad():
                        captured["before"] = algorithm._critic_values(features).clone()
                    normalize(features)

                def record_returns(reward, continuation, values, gamma, lam):
                    captured["values"] = values.clone()
                    captured["targets"] = returns(reward, continuation, values, gamma, lam)
                    return captured["targets"]

                def record_imagination(seed, reference):
                    loss, data = imagine(seed, reference)
                    captured["action_abs_mean"] = data["action_abs_mean"].item()
                    captured["active"] = data["valid"]
                    return loss, data

                with (
                    patch.object(algorithm, "_critic_normalize", side_effect=record_normalize),
                    patch.object(algorithm, "_lambda_returns", side_effect=record_returns),
                    patch.object(algorithm, "imagine", side_effect=record_imagination),
                ):
                    metrics = algorithm.improve_policy(replay, bank)
                active = captured["active"]
                expected_value = captured["values"][:-1][active].mean().item()
                old_value = captured["before"][:-1][active].mean().item()
                self.assertGreater(abs(expected_value - old_value), 1e-6)
                self.assertAlmostEqual(metrics["critic_value_mean"], expected_value)
                self.assertAlmostEqual(metrics["critic_target_mean"], captured["targets"][active].mean().item())
                self.assertEqual(metrics["imagination_action_abs_mean"], captured["action_abs_mean"])
                self.assertNotIn("action_abs_mean", metrics)

    def test_depth_first_step_error_ignores_invalid_physics_targets(self):
        algorithm, replay, _ = depth_fixture()
        batch = replay.latest_windows(2, algorithm.cfg.world_window, "cpu")
        batch["valid"][0].zero_()
        expected = algorithm.world_loss(batch)
        changed = {key: value.clone() for key, value in batch.items()}
        changed["next_state"][0, :, :29] += 1000
        actual = algorithm.world_loss(changed)
        for observed, baseline in zip(actual, expected, strict=True):
            torch.testing.assert_close(observed, baseline, rtol=0, atol=0)

    def test_world_diagnostics_pool_valid_predictions_without_reweighting_optimization(self):
        math, cfg, _, seed = fixture()
        cfg.world_batches = 2
        algorithm = SuperMimic(math, cfg)
        replay = ReplayBuffer(4, 2)
        for _ in range(2):
            replay.append(**transition(seed["state"], seed["context"]))
        batch = replay.latest_windows(2, cfg.world_window, "cpu")
        batches = [{key: value.clone() for key, value in batch.items()} for _ in range(2)]
        batches[0]["valid"][:] = torch.tensor([[True, True], [True, False]])
        batches[1]["valid"][:] = torch.tensor([[True, False], [False, False]])
        # Prediction error is deliberately different in batches with 2 and 1
        # valid first endpoints, and only batch 0 has a valid final endpoint.
        batches[0]["next_state"][:, 0, 58] += 1
        batches[0]["next_state"][:, 1, 58] += 2
        batches[1]["next_state"][:, 0, 58] += 3
        with torch.no_grad():
            expected = [algorithm.world_loss(row) for row in batches]
        expected_gradients = []
        for row in batches:
            algorithm.world.zero_grad(set_to_none=True)
            algorithm.world_loss(row)[0].backward()
            expected_gradients.append([parameter.grad.clone() for parameter in algorithm.world.parameters()])
        gradients = []

        def observe_step(model, optimizer):
            gradients.append([parameter.grad.clone() for parameter in model.parameters()])
            return torch.zeros(())

        fake_replay = SimpleNamespace(windows=lambda *args: batches.pop(0))
        with patch.object(algorithm, "_step", side_effect=observe_step):
            metrics = algorithm.fit_world(fake_replay)
        objective = sum(row[0].item() for row in expected) / 2
        self.assertAlmostEqual(metrics["world_loss"], objective)
        self.assertAlmostEqual(metrics["world_loss_per_step"], objective / cfg.world_window)
        self.assertAlmostEqual(metrics["world_loss_per_valid_step"], objective)
        self.assertAlmostEqual(metrics["world_error_first"], (2 * expected[0][1] + expected[1][1]).item() / 3)
        self.assertAlmostEqual(metrics["world_error_last"], expected[0][2].item())
        self.assertEqual(metrics["world_valid_first_windows"], 3)
        self.assertEqual(metrics["world_valid_last_windows"], 1)
        self.assertEqual(metrics["world_valid_step_fraction"], 0.5)
        # Changing diagnostic denominators must not change the training loss
        # gradients consumed by the optimizer, including the partly valid batch.
        for actual, baseline in zip(gradients, expected_gradients, strict=True):
            for observed, target in zip(actual, baseline, strict=True):
                torch.testing.assert_close(observed, target, rtol=0, atol=0)

    def test_missing_world_endpoints_are_not_reported_as_zero_error(self):
        math, cfg, _, seed = fixture()
        algorithm = SuperMimic(math, cfg)
        replay = ReplayBuffer(4, 2)
        for _ in range(2):
            replay.append(**transition(seed["state"], seed["context"]))
        batch = replay.latest_windows(2, cfg.world_window, "cpu")
        batch["valid"].zero_()
        with patch.object(algorithm, "_step", return_value=torch.zeros(())):
            metrics = algorithm.fit_world(SimpleNamespace(windows=lambda *args: batch))
        self.assertEqual(metrics["world_loss"], 0)
        self.assertEqual(metrics["world_valid_step_fraction"], 0)
        self.assertEqual(metrics["world_valid_first_windows"], 0)
        self.assertEqual(metrics["world_valid_last_windows"], 0)
        for key in ("world_error_first", "world_error_last", "world_loss_per_valid_step"):
            self.assertNotIn(key, metrics)

    def test_perception_weight_tracks_observed_finite_supervision_without_changing_gradients(self):
        loss_fn = depth_module("learning.depth_models").masked_map_loss
        predicted = torch.tensor([[[[2.0, 4.0, 7.0, 8.0]], [[1.0, 0.5, 0.0, 1.0]]]], requires_grad=True)
        target = torch.tensor([[[0.0, 0.0, 0.0, float("nan")]]])
        known = torch.tensor([[[1.0, 0.5, 1.0, 1.0]]])
        original = loss_fn(predicted, target, known)
        expected_gradient = torch.autograd.grad(original, predicted)[0]
        actual, weight = loss_fn(predicted, target, known, return_weight=True)
        actual_gradient = torch.autograd.grad(actual, predicted)[0]
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
        self.assertEqual(weight.item(), 1.25)
        self.assertAlmostEqual(actual.item(), 8 / 1.25, places=6)

    def test_perception_rmse_pools_supervised_weight_and_omits_empty_estimates(self):
        algorithm, replay, _ = depth_fixture()
        parameter = next(algorithm.perception.parameters())

        def update_metrics(losses, weights):
            algorithm.cfg.perception_updates = len(losses)
            outputs = [
                (parameter.sum() * 0 + loss, torch.tensor(0.5), torch.tensor(weight))
                for loss, weight in zip(losses, weights, strict=True)
            ]
            with (
                patch.object(type(algorithm).__mro__[1], "fit_world", return_value={}),
                patch.object(algorithm, "_perception_loss", side_effect=outputs),
                patch.object(algorithm, "_step", return_value=torch.zeros(())),
            ):
                return algorithm.fit_world(replay)

        metrics = update_metrics([1.0, 0.0, 9.0], [100.0, 0.0, 1.0])
        self.assertAlmostEqual(metrics["perception_loss"], 10 / 3)
        self.assertAlmostEqual(metrics["perception_rmse_m"], (109 / 101) ** 0.5)
        self.assertEqual(metrics["perception_supervised_weight"], 101)
        # A fractional mask weight below one must undo the optimizer's clamped
        # denominator before calculating weighted MSE: 4 / 0.25 = 16 m^2.
        fractional = update_metrics([4.0], [0.25])
        self.assertEqual(fractional["perception_loss"], 4)
        self.assertEqual(fractional["perception_rmse_m"], 4)
        empty = update_metrics([0.0], [0.0])
        self.assertEqual(empty["perception_loss"], 0)
        self.assertEqual(empty["perception_supervised_weight"], 0)
        self.assertNotIn("perception_rmse_m", empty)


if __name__ == "__main__":
    unittest.main()
