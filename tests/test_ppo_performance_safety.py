r"""用途：
Regression checks for optional execution optimizations and anomaly reporting.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_ppo_performance_safety.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from whole_body_tracking.rsl_rl.algorithms.ppo import AnomalyLogger
from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from whole_body_tracking.rsl_rl.storage.rollout_storage import RolloutStorage
from whole_body_tracking.rsl_rl.utils.performance import all_finite, prune_clean_command_observation


class PerformanceSafetyTest(unittest.TestCase):
    def test_flags_keep_nan_and_both_infinities(self):
        self.assertTrue(all_finite([None, torch.tensor([]), torch.ones(3)]))
        for bad in (float("nan"), float("inf"), -float("inf")):
            self.assertFalse(all_finite([torch.ones(4), None, torch.tensor([1.0, bad])]))

    def test_runner_retains_detailed_bad_observation_error(self):
        runner = OnPolicyRunner.__new__(OnPolicyRunner)
        runner.validate_finite = True
        runner.alg = SimpleNamespace(batch_finite_checks=True)
        runner.env = SimpleNamespace()
        runner._check_finite(policy=torch.ones(2, 3), optional=None)
        with self.assertRaisesRegex(FloatingPointError, "policy"):
            runner._check_finite(policy=torch.tensor([[float("nan")]]))

    def test_parameter_anomaly_still_names_the_bad_parameter(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = AnomalyLogger(directory, rank=0, batch_finite_checks=True)
            logger.log_post_step_anomaly(ppo_iter=1, epoch_idx=0, mb_idx=0,
                                        named_params=[("good", torch.nn.Parameter(torch.ones(1))),
                                                      ("bad_weight", torch.nn.Parameter(torch.tensor([float("inf")])) )])
            self.assertIn("bad_weight", Path(logger.path).read_text())

    def test_pruning_keeps_required_or_custom_clean_observations(self):
        def command():
            pass
        command.__module__ = "whole_body_tracking.tasks.tracking.mdp.observations"
        command.__name__ = "motion_command_observations"
        def config():
            clean = SimpleNamespace(func=command, params=dict(apply_noise=False, window=10), clip=(-50, 50))
            policy = SimpleNamespace(func=command, params=dict(apply_noise=True, window=10), clip=(-50, 50))
            return SimpleNamespace(observations=SimpleNamespace(
                clean_command=SimpleNamespace(command_obs=clean, enable_corruption=False),
                policy=SimpleNamespace(command_obs=policy)))
        for coefficients in ({}, {"motion_reconstruction_coef": 1}, {"cycle_consistency_coef": 1}):
            cfg = config()
            alg = dict(prune_unused_buffers=True, **coefficients)
            self.assertEqual(prune_clean_command_observation(cfg, alg), not bool(coefficients))
        cfg = config()
        cfg.observations.clean_command.extra = SimpleNamespace(func=command)
        self.assertFalse(prune_clean_command_observation(cfg, dict(prune_unused_buffers=True)))
        cfg = config()
        command.__module__ = "custom"
        self.assertFalse(prune_clean_command_observation(cfg, dict(prune_unused_buffers=True)))

    def test_actual_a3u_config_allows_noiseless_duplicate_pruning(self):
        from whole_body_tracking.tasks.tracking.config.a3u.flat_env_cfg import A3UFlatEnvCfg

        cfg = A3UFlatEnvCfg()
        self.assertTrue(prune_clean_command_observation(cfg, dict(prune_unused_buffers=True)))
        self.assertIsNone(cfg.observations.clean_command)

    def test_storage_default_retains_next_observation(self):
        for prune in (False, True):
            storage = RolloutStorage("rl", 4, 2, [3], [5], [2], store_next_privileged_observations=not prune)
            self.assertEqual(storage.next_privileged_observations is None, prune)
            batch = next(storage.mini_batch_generator(1, 1))
            self.assertEqual(batch[-2] is None, prune)

    def test_batched_rollout_recovery_restores_normalizers(self):
        from test_nonfinite_rollout_recovery import _Environment, _runner

        env = _Environment()
        runner = _runner(env)
        runner.alg.batch_finite_checks = True
        runner.learn(1)
        self.assertEqual(env.resets, 1)
        self.assertEqual(runner.alg.updates, 1)
        self.assertEqual(runner.alg.storage_clears, 1)
        self.assertEqual(int(runner.obs_normalizer.calls), 2)


if __name__ == "__main__":
    unittest.main()
