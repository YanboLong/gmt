r"""用途：
Full-graph hot-path compilation preserves learning and deployment contracts.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_compilation.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import math
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path

import torch
from test_supermimic_depth_algorithm import fixture as depth_fixture
from test_supermimic_gmt_algorithm import algorithm_fixture as gmt_fixture
from whole_body_tracking.supermimic.learning.algorithm import SuperMimic
from whole_body_tracking.supermimic.learning.config import SuperMimicCfg
from whole_body_tracking.supermimic.learning.config import DepthSuperMimicCfg
from whole_body_tracking.supermimic.depth_exporter import DepthPolicy
from whole_body_tracking.supermimic.exporter import FlatPolicy, _export_graph
from whole_body_tracking.supermimic.learning.config import GmtDepthSuperMimicCfg, GmtSuperMimicCfg
from whole_body_tracking.supermimic.learning.models import RunningNorm, frozen


def fixture(*, depth, gmt):
    if gmt:
        algorithm, replay, bank = gmt_fixture(depth=depth)
    else:
        algorithm, replay, bank = depth_fixture()
        if not depth:
            cfg = SuperMimicCfg(**{field.name: getattr(algorithm.cfg, field.name) for field in fields(SuperMimicCfg)})
            algorithm = SuperMimic(algorithm.math, cfg)
    algorithm.cfg.compile_kernels = False
    algorithm.cfg.compile_backend = "aot_eager"
    algorithm.cfg.amp_dtype = "none"
    # Remove observation noise only in deterministic parity checks; the update
    # test below still exercises the ordinary random replay/push/rollout path.
    algorithm.math.obs_noise.zero_()
    algorithm.configure_kernels()
    compiled = copy.deepcopy(algorithm)
    compiled.cfg.compile_kernels = True
    compiled.configure_kernels()
    return algorithm, compiled, replay, bank


class CompilationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(83)

    def tearDown(self):
        torch._dynamo.reset()

    def test_all_task_defaults_enable_gpu_replay_compilation_and_bf16(self):
        for cfg_type in (SuperMimicCfg, DepthSuperMimicCfg, GmtSuperMimicCfg, GmtDepthSuperMimicCfg):
            with self.subTest(config=cfg_type.__name__):
                cfg = cfg_type()
                self.assertEqual(cfg.replay_device, "gpu")
                self.assertTrue(cfg.compile_kernels)
                self.assertEqual(cfg.compile_backend, "inductor")
                self.assertEqual(cfg.amp_dtype, "bf16")

    def assert_tree_close(self, actual, expected):
        if isinstance(actual, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
        elif isinstance(actual, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in actual:
                self.assert_tree_close(actual[key], expected[key])
        elif isinstance(actual, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected, strict=True):
                self.assert_tree_close(left, right)
        else:
            self.assertEqual(actual, expected)

    def assert_parameter_gradients(self, eager_module, compiled_module, eager_loss, compiled_loss):
        eager_module.zero_grad(set_to_none=True)
        compiled_module.zero_grad(set_to_none=True)
        eager_loss.backward()
        compiled_loss.backward()
        self.assert_tree_close(compiled_loss, eager_loss)
        nonzero = False
        for original, optimized in zip(eager_module.parameters(), compiled_module.parameters(), strict=True):
            if original.grad is None:
                self.assertIsNone(optimized.grad)
            else:
                self.assertTrue(torch.isfinite(optimized.grad).all())
                self.assert_tree_close(optimized.grad, original.grad)
                nonzero = nonzero or bool(original.grad.abs().any())
        self.assertTrue(nonzero)

    def test_running_norm_matches_original_merge_and_whole_batch_cap(self):
        eager = RunningNorm(5, max_count=7)
        compiled = copy.deepcopy(eager)
        update = torch.compile(compiled.update, backend="aot_eager", fullgraph=True)
        samples = []
        for batch in (torch.randn(4, 5), torch.randn(4, 5), torch.full((4, 5), 100.0)):
            eager.update(batch)
            update(batch)
            if len(samples) < 2:
                samples.append(batch)
            self.assert_tree_close(compiled.state_dict(), eager.state_dict())
            all_samples = torch.cat(samples)
            torch.testing.assert_close(eager.mean, all_samples.mean(0))
            torch.testing.assert_close(eager.var, all_samples.var(0, unbiased=False))
            self.assertEqual(eager.count.item(), len(all_samples))
        # Empty updates remain a no-op and must not produce a divide-by-zero.
        before = copy.deepcopy(compiled.state_dict())
        update(torch.empty(0, 5))
        self.assert_tree_close(compiled.state_dict(), before)

    def test_rollout_objective_and_lambda_returns_values_and_gradients(self):
        eager, compiled, _, _ = fixture(depth=False, gmt=False)
        reward = torch.rand(3, 4, requires_grad=True)
        continuation = torch.rand(3, 4, requires_grad=True)
        terminal = torch.randn(4, requires_grad=True)
        arguments = (reward, continuation, terminal)
        optimized_args = tuple(value.detach().clone().requires_grad_() for value in arguments)
        expected = eager._rollout_objective(*arguments)
        actual = compiled._rollout_objective(*optimized_args)
        self.assert_tree_close(actual, expected)
        self.assert_tree_close(
            torch.autograd.grad(actual[0], optimized_args), torch.autograd.grad(expected[0], arguments)
        )
        values = torch.randn(4, 4)
        args = (reward.detach(), continuation.detach(), values, eager.cfg.gamma, eager.cfg.gae_lambda)
        targets = compiled._lambda_returns(*args)
        self.assert_tree_close(targets, eager._lambda_returns(*args))
        self.assertFalse(targets.requires_grad)

    def test_four_variants_compile_learn_restore_and_export(self):
        for gmt in (False, True):
            for depth in (False, True):
                with self.subTest(gmt=gmt, depth=depth):
                    torch._dynamo.reset()
                    eager, compiled, replay, bank = fixture(depth=depth, gmt=gmt)
                    expected_keys = {name: tuple(value) for name, value in eager.state_dict().items()}
                    self.assertIn("collect_action", compiled.kernel_methods())
                    self.assertIn("critic_loss", compiled.kernel_methods())
                    seed = replay.seeds(4, eager.cfg.history_length, "cpu")
                    eager.prepare_seed(seed, bank)
                    count = eager.cfg.future_frames + 1
                    refs = (
                        eager.raw_references(bank, seed["motion"], seed["frame"], count, seed["reference_origin"])[0]
                        if depth
                        else bank.frames(seed["motion"], seed["frame"], count)[0]
                    )
                    state, history, context = seed["state"], seed["history"], seed["context"]
                    actor_args = (state, history, refs)
                    if depth:
                        actor_args += (seed["depth_map"], seed["query_pose"])
                    self.assert_tree_close(compiled._collect_action(*actor_args), eager._collect_action(*actor_args))
                    self.assert_tree_close(compiled.actor.state_dict(), eager.actor.state_dict())
                    self.assert_tree_close(compiled._actor_goal(state, refs), eager._actor_goal(state, refs))
                    goal = eager._critic_goal(state, refs)
                    self.assert_tree_close(compiled._critic_goal(state, refs), goal)
                    self.assert_tree_close(
                        compiled._history_observation(state, context, refs[:, 0]),
                        eager._history_observation(state, context, refs[:, 0]),
                    )
                    self.assert_tree_close(
                        compiled._critic_features(state, refs[:, 0], goal, context),
                        eager._critic_features(state, refs[:, 0], goal, context),
                    )
                    terminal_state = state.detach().clone().requires_grad_()
                    optimized_state = state.detach().clone().requires_grad_()
                    tail = (refs[:, 0], goal, context)
                    if depth:
                        tail += (seed["terrain_id"],)
                    with frozen(eager.critic, compiled.critic):
                        expected = eager._terminal_value(terminal_state, *tail)
                        actual = compiled._terminal_value(optimized_state, *tail)
                        self.assert_tree_close(actual, expected)
                        self.assert_tree_close(
                            torch.autograd.grad(actual.sum(), optimized_state),
                            torch.autograd.grad(expected.sum(), terminal_state),
                        )
                    # Move near the smooth termination threshold to test its
                    # nonzero derivative, including GMT torso FK.
                    near_limit = state.clone()
                    near_limit[:, 2 * eager.math.layout.joints + 2] += 0.22
                    original = near_limit.detach().requires_grad_()
                    optimized = near_limit.detach().clone().requires_grad_()
                    expected = eager._continuation(original, refs[:, 0])
                    actual = compiled._continuation(optimized, refs[:, 0])
                    self.assert_tree_close(actual, expected)
                    grad = torch.autograd.grad(actual.sum(), optimized)
                    self.assertGreater(grad[0].abs().sum().item(), 0)
                    self.assert_tree_close(grad, torch.autograd.grad(expected.sum(), original))

                    batch = replay.latest_windows(2, eager.cfg.world_window, "cpu")
                    transition = {key: value[:, 0] for key, value in batch.items() if key not in ("episode", "valid")}
                    eager._observe_transition(transition)
                    compiled._observe_transition(transition)
                    self.assert_tree_close(compiled.world.state_dict(), eager.world.state_dict())
                    self.assert_parameter_gradients(
                        eager.world, compiled.world, eager._world_loss(batch)[0], compiled._world_loss(batch)[0]
                    )
                    features = torch.randn(7, eager.critic.net[0].in_features)
                    eager._critic_normalize(features)
                    compiled._critic_normalize(features)
                    self.assert_tree_close(compiled.critic.norm.state_dict(), eager.critic.norm.state_dict())
                    self.assert_tree_close(compiled._critic_values(features), eager._critic_values(features))
                    targets = torch.randn(7)
                    self.assert_parameter_gradients(
                        eager.critic,
                        compiled.critic,
                        eager._critic_loss(features, targets),
                        compiled._critic_loss(features, targets),
                    )

                    # This also exercises compiled imagination/rewards, replay
                    # sampling and every learner's real optimizer update.
                    metrics = compiled.fit_world(replay, bank)
                    metrics.update(compiled.improve_policy(replay, bank))
                    self.assertTrue(all(math.isfinite(value) for value in metrics.values()), metrics)
                    self.assertGreater(metrics["actor_grad_norm"], 0)
                    saved = copy.deepcopy(compiled.state_dict())
                    self.assertEqual(expected_keys, {name: tuple(value) for name, value in saved.items()})
                    self.assertFalse(any("_orig_mod" in str(key) for value in saved.values() for key in value))
                    eager.load_state_dict(saved)
                    for name in ("world", "actor", "critic", *(("perception",) if depth else ())):
                        self.assert_tree_close(getattr(eager, name).state_dict(), getattr(compiled, name).state_dict())
                    self.assert_export(compiled, actor_args, depth)

    def assert_export(self, algorithm, actor_args, depth):
        """A trained compiled learner still exposes ordinary ONNX-exportable modules."""
        actor = copy.deepcopy(algorithm.actor).eval()
        actor.amp = "none"
        state, history, refs = actor_args[:3]
        goal = algorithm.actor_goal(state, refs)
        history, goal = history[:1].flatten(1), goal[:1]
        if depth:
            policy = DepthPolicy(
                actor, copy.deepcopy(algorithm.perception), algorithm.cfg.history_length, algorithm.map_cfg
            )
            inputs = (history, goal, actor_args[3][:1], actor_args[4][:1])
            names = ["proprio", "goal", "map", "query"]
        else:
            policy = FlatPolicy(actor, algorithm.cfg.history_length)
            inputs = (torch.cat((history, goal), -1),)
            names = ["observations"]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "policy.onnx"
            error = _export_graph(policy.eval(), destination, [inputs, inputs], names, "actions")
            self.assertLess(error, 2e-5)
            self.assertTrue(destination.is_file())


if __name__ == "__main__":
    unittest.main()
