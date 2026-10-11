import unittest
from types import SimpleNamespace

import torch

from whole_body_tracking.utils.proprioception_history import (
    push_proprioception_history as push,
    reset_proprioception_history as reset,
)


class ProprioceptionHistoryTest(unittest.TestCase):
    def test_clip_switch_refills_both_groups_for_selected_env(self):
        env = SimpleNamespace(num_envs=2, episode_length_buf=torch.tensor([20, 30]))
        for key in ("policy", "critic"):
            push(env, key, torch.tensor([[1.0], [2.0]]), 3)
        reset(env, torch.tensor([0]))
        for key in ("policy", "critic"):
            actual = push(env, key, torch.tensor([[10.0], [20.0]]), 3)
            self.assertEqual(actual.squeeze(-1).tolist(), [[10.0, 10.0, 10.0], [2.0, 2.0, 20.0]])
        actual = push(env, "policy", torch.tensor([[11.0], [21.0]]), 3)
        self.assertEqual(actual[0, :, 0].tolist(), [10.0, 10.0, 11.0])

    def test_episode_reset_and_first_use_refill_history(self):
        env = SimpleNamespace(num_envs=1, episode_length_buf=torch.tensor([5]))
        push(env, "policy", torch.tensor([[1.0]]), 3)
        env.episode_length_buf.zero_()
        self.assertEqual(push(env, "policy", torch.tensor([[4.0]]), 3).flatten().tolist(), [4.0] * 3)
        reset(env)
        self.assertEqual(push(env, "new_group", torch.tensor([[6.0]]), 3).flatten().tolist(), [6.0] * 3)


if __name__ == "__main__":
    unittest.main()
