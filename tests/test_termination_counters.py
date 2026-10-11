"""Exercise termination streaks with the simulator's increment-before-check order."""

import unittest
from types import SimpleNamespace

import torch

from whole_body_tracking.utils.termination_counters import (
    check_continuous_termination,
    reset_termination_counters,
)


def make_env(dt=0.02):
    return SimpleNamespace(
        cfg=SimpleNamespace(decimation=1, sim=SimpleNamespace(dt=dt)),
        num_envs=2,
        device="cpu",
        episode_length_buf=torch.zeros(2, dtype=torch.long),
    )


class TerminationCountersTest(unittest.TestCase):
    def step(self, env, condition=(True, True), name="orientation", duration=0.5):
        env.episode_length_buf += 1
        return check_continuous_termination(env, torch.tensor(condition), name, duration)

    def test_episode_reset_preserves_full_grace_period(self):
        env = make_env()
        for _ in range(24):
            self.assertFalse(self.step(env).any())
        self.assertTrue(self.step(env).all())
        env.episode_length_buf[0] = 0
        self.assertEqual(self.step(env).tolist(), [False, True])
        for _ in range(23):
            self.assertFalse(self.step(env)[0])
        self.assertTrue(self.step(env)[0])

    def test_healthy_step_breaks_streak(self):
        env = make_env()
        for _ in range(24):
            self.step(env)
        self.assertEqual(self.step(env, (False, True)).tolist(), [False, True])
        self.assertFalse(self.step(env)[0])

    def test_motion_resample_clears_all_terms_only_for_selected_envs(self):
        env = make_env()
        for _ in range(25):
            self.step(env)
            check_continuous_termination(env, torch.ones(2, dtype=torch.bool), "height")
        reset_termination_counters(env, torch.tensor([0]))
        self.assertEqual(self.step(env).tolist(), [False, True])
        self.assertEqual(check_continuous_termination(
            env, torch.ones(2, dtype=torch.bool), "height"
        ).tolist(), [False, True])
        reset_termination_counters(env)
        self.assertFalse(self.step(env).any())

    def test_environments_do_not_share_state(self):
        first, second = make_env(), make_env()
        for _ in range(25):
            self.step(first)
        # Also cover randomized initial episode lengths used by the runner.
        second.episode_length_buf.fill_(100)
        self.assertFalse(self.step(second).any())

    def test_motion_command_resample_resets_streak_before_writing_robot(self):
        from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
        from whole_body_tracking.utils.proprioception_history import push_proprioception_history

        env = make_env()
        for _ in range(25):
            self.step(env)
        push_proprioception_history(env, "policy", torch.ones(2, 1), 3)
        writes = []

        def write_root(state, *, env_ids):
            writes.append(env_ids.tolist())
            self.assertEqual(env._tracking_termination_counters["orientation"].tolist(), [0, 25])

        command = SimpleNamespace(
            _env=env,
            device="cpu",
            cfg=SimpleNamespace(pose_range={}, velocity_range={}, joint_position_range=(0.0, 0.0)),
            _refresh_motion_cache=lambda ids: None,
            body_pos_w=torch.zeros(2, 1, 3),
            body_quat_w=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).repeat(2, 1, 1),
            body_lin_vel_w=torch.zeros(2, 1, 3),
            body_ang_vel_w=torch.zeros(2, 1, 3),
            joint_pos=torch.zeros(2, 1),
            joint_vel=torch.zeros(2, 1),
            robot=SimpleNamespace(
                data=SimpleNamespace(soft_joint_pos_limits=SimpleNamespace(
                    torch=torch.tensor([[[-1.0, 1.0]]]).repeat(2, 1, 1)
                )),
                write_joint_state_to_sim=lambda *args, **kwargs: None,
                write_root_state_to_sim=write_root,
            ),
        )
        MotionCommand._resample_normal_command(command, torch.tensor([0]))
        self.assertEqual(writes, [[0]])
        self.assertEqual(self.step(env).tolist(), [False, True])
        history = push_proprioception_history(env, "policy", torch.full((2, 1), 5.0), 3)
        self.assertEqual(history[:, :, 0].tolist(), [[5.0, 5.0, 5.0], [1.0, 1.0, 5.0]])

    def test_duration_rounds_up_to_a_complete_control_step(self):
        env = make_env(dt=0.03)
        for _ in range(16):
            self.assertFalse(self.step(env).any())
        self.assertTrue(self.step(env).all())


if __name__ == "__main__":
    unittest.main()
