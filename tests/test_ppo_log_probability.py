"""Run a real PPO minibatch with an unchanged policy and extreme log densities."""

import unittest

import torch

from whole_body_tracking.rsl_rl.algorithms.ppo import PPO
from whole_body_tracking.rsl_rl.modules.actor_critic import ActorCritic


class PpoLogProbabilityTest(unittest.TestCase):
    def test_unchanged_policy_has_unit_ratio_for_small_and_large_noise(self):
        for std in (0.05, 5.0):
            with self.subTest(std=std):
                torch.manual_seed(123)
                policy = ActorCritic(2, 2, 29, actor_hidden_dims=[8], critic_hidden_dims=[8], init_noise_std=std)
                ppo = PPO(policy, learning_rate=0.0, critic_learning_rate=0.0, desired_kl=None)
                ppo._anomaly_logger = None
                n = 1024
                ppo.init_storage("rl", n, 1, [2], [2], [29])
                obs = torch.zeros(n, 2)
                with torch.no_grad():
                    ppo.act(obs, obs)
                    self.assertTrue((ppo.transition.actions_log_prob.abs() > 50).any())
                    ppo.process_env_step(torch.zeros(n), torch.zeros(n), {}, obs)
                ppo.storage.returns.copy_(ppo.storage.values)
                ppo.storage.advantages.fill_(1.0)
                loss = ppo.update()
                # -advantage * ratio must be -1 before any parameter change.
                self.assertAlmostEqual(loss["surrogate"], -1.0, places=5)


if __name__ == "__main__":
    unittest.main()
