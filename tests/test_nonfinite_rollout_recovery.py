"""Check that a rejected rollout never reaches the PPO update."""

import unittest
from types import SimpleNamespace

import torch

from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner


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
        self.steps = 0
        self.resets = 0
        self.episode_length_buf = torch.zeros(1, dtype=torch.long)

    def get_observations(self):
        return {"policy": torch.zeros((1, 1)), "critic": torch.zeros((1, 1))}

    def step(self, actions):
        self.steps += 1
        bad = self.always_bad or self.steps == 2
        policy = torch.tensor([[float("nan") if bad else 0.0]])
        return {"policy": policy, "critic": torch.zeros((1, 1))}, torch.zeros(1), torch.zeros(1), {}

    def reset(self):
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
        # Initial observation + reset observation + two accepted rollout steps.
        # Statistics from the rejected rollout itself must still be rolled back.
        self.assertEqual(int(runner.obs_normalizer.calls), 4)
        self.assertEqual(runner.current_learning_iteration, 0)

    def test_repeated_failure_stops(self):
        env = _Environment(always_bad=True)
        runner = _runner(env, max_retries=2)
        with self.assertRaisesRegex(FloatingPointError, "2 consecutive discarded rollouts"):
            runner.learn(1)
        self.assertEqual(runner.alg.updates, 0)

    def test_start_and_recovery_use_restored_normalization(self):
        from whole_body_tracking.rsl_rl.modules.normalizer import EmpiricalNormalization

        runner = _runner(_Environment())
        # Frozen nontrivial statistics emulate a restored checkpoint. Both policy
        # and critic should see normalized zero observations on every action.
        for attr in ("obs_normalizer", "privileged_obs_normalizer"):
            normalizer = EmpiricalNormalization(1, eps=0.0, until=1)
            normalizer._mean.fill_(6.0)
            normalizer._std.fill_(2.0)
            normalizer.count.fill_(1)
            setattr(runner, attr, normalizer)
        seen = []
        act = runner.alg.act

        def record(obs, critic, command):
            seen.append((obs.item(), critic.item()))
            return act(obs, critic, command)

        runner.alg.act = record
        runner.learn(1)
        self.assertEqual(seen, [(-3.0, -3.0)] * 4)

    def test_no_privileged_observation_reuses_normalized_policy_input(self):
        class Shift(torch.nn.Module):
            def forward(self, value):
                return value + 3.0

        runner = _runner(_Environment())
        runner.privileged_obs_type = None
        runner.obs_normalizer = Shift()
        seen = []
        act = runner.alg.act

        def record(obs, critic, command):
            seen.append((obs.item(), critic.item()))
            return act(obs, critic, command)

        runner.alg.act = record
        runner.learn(1)
        self.assertEqual(seen, [(3.0, 3.0)] * 4)


if __name__ == "__main__":
    unittest.main()
