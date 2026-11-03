"""Static dynamics compression must preserve window and episode-history semantics."""

import unittest

import torch
from whole_body_tracking.supermimic.learning.gmt_replay import GmtReplayBuffer


class GmtReplayTests(unittest.TestCase):
    def transition(self, t):
        context = torch.zeros(2, 121)
        context[:, 0] = torch.tensor([0.4, 1.1])
        context[:, 1:30] = t * 0.001
        context[:, 30:] = torch.arange(91)[None] + torch.arange(2)[:, None] * 100
        return dict(
            state=torch.full((2, 100), float(t)),
            next_state=torch.full((2, 100), float(t + 1)),
            action=torch.full((2, 29), float(t + 1)),
            context=context,
            reward=torch.zeros(2),
            terminated=torch.tensor([t == 1, False]),
            truncated=torch.zeros(2, dtype=torch.bool),
            motion=torch.tensor([0, 1]),
            frame=torch.full((2,), t),
            push=torch.zeros(2, 6),
            push_countdown=torch.full((2,), 200 - t),
        )

    def test_reconstruction_and_reset_safe_history(self):
        replay = GmtReplayBuffer(4, 2)
        for t in range(6):
            replay.append(**self.transition(t))
        self.assertEqual(replay.data["context"].shape, (4, 2, 29))
        window = replay.latest_windows(2, 4, "cpu")
        self.assertTrue(torch.equal(window["context"][0, 0], self.transition(2)["context"][0]))
        self.assertTrue(torch.equal(window["context"][1, 3], self.transition(5)["context"][1]))
        sample = replay.seeds(100, 10, "cpu")
        self.assertEqual(sample["history_context"].shape, (100, 10, 121))
        for i in range(100):
            env = int(sample["motion"][i])
            t = int(sample["frame"][i])
            self.assertTrue(torch.equal(sample["context"][i], self.transition(t)["context"][env]))
            for h in range(10):
                ht = int(sample["history_frame"][i, h])
                self.assertTrue(torch.equal(sample["history_context"][i, h], self.transition(ht)["context"][env]))
        sampled = replay.windows(32, 3, "cpu")
        self.assertEqual(sampled["context"].shape, (32, 3, 121))

    def test_action_alias_survives_wraparound_and_terminal_steps(self):
        replay = GmtReplayBuffer(4, 2)
        for t in range(6):
            transition = self.transition(t)
            replay.append(**transition)
            torch.testing.assert_close(replay.data["next_state"][t % 4], transition["next_state"])
            torch.testing.assert_close(replay.data["action"][t % 4], transition["action"])
        self.assertEqual(
            replay.data["action"].untyped_storage().data_ptr(),
            replay.data["next_state"].untyped_storage().data_ptr(),
        )
        for batch in (replay.latest_windows(2, 4, "cpu"), replay.windows(32, 3, "cpu"), replay.seeds(32, 10, "cpu")):
            torch.testing.assert_close(batch["action"], batch["next_state"][..., 71:], rtol=0, atol=0)
            self.assertEqual(
                batch["action"].untyped_storage().data_ptr(), batch["next_state"].untyped_storage().data_ptr()
            )
        bad = self.transition(6)
        bad["action"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "same executed action"):
            replay.append(**bad)
        self.assertEqual(replay.total, 6)

    def test_cannot_silently_change_static_dynamics(self):
        replay = GmtReplayBuffer(3, 2)
        replay.append(**self.transition(0))
        bad = self.transition(1)
        bad["context"][:, 33] += 0.1
        with self.assertRaisesRegex(ValueError, "Startup dynamics changed"):
            replay.append(**bad)


if __name__ == "__main__":
    unittest.main()
