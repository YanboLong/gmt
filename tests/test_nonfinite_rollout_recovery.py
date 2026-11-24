r"""用途：
Check that a rejected rollout never reaches the PPO update.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_nonfinite_rollout_recovery.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    分布式用例使用 CPU/Gloo 子进程，需要允许本机 socket；不启动 DLC。
"""

import unittest
import datetime
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from whole_body_tracking.rsl_rl.modules.normalizer import EmpiricalNormalization


class _Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.reset_count = 0

    def reset(self, dones):
        self.reset_count += 1


class _Normalizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))

    def forward(self, value):
        self.calls += 1
        return value


class _Algorithm:
    def __init__(self):
        self.rnd = False
        self.policy = _Policy()
        self.storage = SimpleNamespace(clear=self._clear_storage)
        self.transition = SimpleNamespace(clear=self._clear_transition)
        self.storage_clears = 0
        self.transition_clears = 0
        self.updates = 0
        self.returns = 0

    def _clear_storage(self):
        self.storage_clears += 1

    def _clear_transition(self):
        self.transition_clears += 1

    def act(self, obs, critic, command):
        return torch.zeros((1, 1))

    def process_env_step(self, *args):
        pass

    def compute_returns(self, critic):
        self.returns += 1

    def amp_step(self, env, dones):
        return None

    def update(self):
        self.updates += 1
        return {"value_loss": 0.0}

    def update_amp(self):
        return {}


class _Environment:
    num_envs = 1
    device = "cpu"
    max_episode_length = 100

    def __init__(self, always_bad=False):
        self.always_bad = always_bad
        self.bad_steps = {2}
        self.steps = 0
        self.resets = 0
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)

    def get_observations(self):
        return {"policy": torch.zeros((1, 1)), "critic": torch.zeros((1, 1))}

    def step(self, actions):
        self.steps += 1
        # Isaac Lab command metrics are replaced with tensors made during rollout.
        self.metric = torch.zeros(1)
        bad = self.always_bad or self.steps in self.bad_steps
        policy = torch.tensor([[float("nan") if bad else 0.0]])
        return {"policy": policy, "critic": torch.zeros((1, 1))}, torch.zeros(1), torch.zeros(1), {}

    def reset(self):
        self.metric[:] = 0
        self.resets += 1
        return self.get_observations(), {}


def _runner(env, max_retries=5):
    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    runner.env = env
    runner.alg = _Algorithm()
    runner.device = "cpu"
    runner.cfg = {}
    runner.log_dir = None
    runner.writer = None
    runner.disable_logs = True
    runner.training_type = "rl"
    runner.privileged_obs_type = "critic"
    runner.clean_command_obs_type = None
    runner.obs_normalizer = _Normalizer()
    runner.privileged_obs_normalizer = torch.nn.Identity()
    runner.empirical_normalization = False
    runner.is_distributed = False
    runner.num_steps_per_env = 2
    runner.current_learning_iteration = 0
    runner.discard_nonfinite_rollouts = True
    runner.max_consecutive_discarded_rollouts = max_retries
    runner.validate_finite = True
    return runner


class NonfiniteRolloutRecoveryTest(unittest.TestCase):
    def test_pool_rotation_resets_before_next_rollout(self):
        env = _Environment()
        env.bad_steps.clear()
        runner = _runner(env)
        seen_iterations = []

        def prepare(iteration):
            seen_iterations.append(iteration)
            return iteration == 2

        command = SimpleNamespace(prepare_iteration=prepare)
        env.command_manager = SimpleNamespace(active_terms=["motion"], get_term=lambda _: command)
        seen_resets = []
        original_act = runner.alg.act

        def act(*args):
            seen_resets.append(env.resets)
            return original_act(*args)

        runner.alg.act = act
        runner.learn(3)
        self.assertEqual(seen_iterations, [0, 1, 2])
        self.assertEqual(seen_resets, [0, 0, 0, 0, 1, 1])
        self.assertEqual(runner.alg.policy.reset_count, 1)
        self.assertEqual(runner.alg.updates, 3)

    def test_empirical_normalizers_restore_after_inference_rollout(self):
        env = _Environment()
        runner = _runner(env)
        runner.obs_normalizer = EmpiricalNormalization(1)
        runner.privileged_obs_normalizer = EmpiricalNormalization(1)
        runner.empirical_normalization = True
        runner.learn(1)
        self.assertEqual(env.resets, 1)
        self.assertEqual(runner.alg.updates, 1)
        for normalizer in (runner.obs_normalizer, runner.privileged_obs_normalizer):
            self.assertEqual(int(normalizer.count), 2)
            self.assertFalse(normalizer._std.is_inference())
            self.assertTrue(torch.isfinite(normalizer._std).all())

    def test_discard_and_retry_same_iteration(self):
        env = _Environment()
        runner = _runner(env)
        runner.learn(1)
        self.assertEqual(env.resets, 1)
        self.assertEqual(env.steps, 4)
        self.assertEqual(runner.alg.storage_clears, 1)
        self.assertEqual(runner.alg.transition_clears, 1)
        self.assertEqual(runner.alg.returns, 1)
        self.assertEqual(runner.alg.updates, 1)
        self.assertEqual(int(runner.obs_normalizer.calls), 2)
        self.assertEqual(runner.current_learning_iteration, 0)

    def test_repeated_failure_stops(self):
        env = _Environment(always_bad=True)
        runner = _runner(env, max_retries=2)
        with self.assertRaisesRegex(FloatingPointError, "2 consecutive discarded rollouts"):
            runner.learn(1)
        self.assertEqual(runner.alg.updates, 0)

    def test_one_rank_failure_discards_on_every_rank(self):
        import torch.multiprocessing as mp

        for batch_checks in (False, True):
            with self.subTest(batch_finite_checks=batch_checks):
                with tempfile.TemporaryDirectory() as directory:
                    rendezvous = str(Path(directory) / "gloo")
                    context = mp.get_context("spawn")
                    processes = [context.Process(target=_distributed_recovery, args=(rank, rendezvous, batch_checks)) for rank in range(2)]
                    try:
                        for process in processes:
                            process.start()
                        for process in processes:
                            process.join(timeout=40)
                            self.assertFalse(process.is_alive(), "Rollout recovery desynchronized distributed ranks")
                            self.assertEqual(process.exitcode, 0)
                    finally:
                        for process in processes:
                            if process.is_alive():
                                process.terminate()
                            process.join(timeout=5)


def _distributed_recovery(rank, rendezvous, batch_checks=False):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=20))
    try:
        env = _Environment()
        env.bad_steps = {1} if rank == 0 else set()
        runner = _runner(env)
        runner.alg.batch_finite_checks = batch_checks
        runner.is_distributed = True
        runner.gpu_global_rank = rank
        runner.alg.broadcast_parameters = lambda: None
        runner.learn(1)
        assert env.resets == 1, (rank, env.resets)
        assert runner.alg.updates == 1
        assert runner.alg.returns == 1
        assert runner.alg.storage_clears == 1
        assert int(runner.obs_normalizer.calls) == 2
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
