import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from test_nonfinite_rollout_recovery import _Environment, _runner


def make_command(num_envs=2):
    command = MotionCommand.__new__(MotionCommand)
    command._env = SimpleNamespace(num_envs=num_envs, device="cpu")
    command.num_motions = 2
    command.motion_files = ["/motions/a.npz", "/motions/b.npz"]
    command.motion_lengths = torch.tensor([100, 200])
    command.bin_counts = torch.tensor([1, 2])
    command.motion_sample_weights = torch.tensor([0.25, 0.75])
    command.motion_effective_lengths = command.motion_lengths.clone()
    command.sim_dt = 0.02
    command.max_episode_steps = 500
    command._tracking_sampling_enabled = True
    command._global_sim_step = 200000
    command._motion_metrics_step = 17
    command.cfg = SimpleNamespace(
        cap_beta=2.0, tracking_min_steps=1, weight_fail=0.35,
        weight_tracking=0.25, weight_novel=0.01,
        motion_sampling_warmup_s=150, motion_sampling_ramp_s=1000,
        motion_sampling_schedule="linear",
    )
    for i, name in enumerate(command._sampling_tensor_names()):
        shape = (2, 2) if "bin_" in name else (2,)
        setattr(command, name, torch.arange(1, 1 + torch.tensor(shape).prod().item()).reshape(shape).float() * (i + 1))
    command.adaptive_weights = torch.tensor([0.2, 0.8])
    command.motion_indices = torch.zeros(num_envs, dtype=torch.long)
    command.time_steps = torch.zeros(num_envs, dtype=torch.long)
    command._all_env_ids = torch.arange(num_envs)
    command._env_bin_error_sum = torch.ones(num_envs, 2)
    command._env_bin_steps = torch.ones(num_envs, 2)
    command._last_jitter_global_step = torch.zeros(num_envs, dtype=torch.long)
    command.metrics = {name: torch.zeros(num_envs) for name in (
        "sampling_tracking_error_mean", "sampling_tracking_error_max", "motion_sampling_prob_entropy"
    )}
    return command


class MotionSamplingCheckpointTest(unittest.TestCase):
    def test_roundtrip_preserves_statistics_and_sampling_distribution(self):
        source, target = make_command(), make_command(num_envs=4)
        state = source.sampling_state_dict()
        for name in target._sampling_tensor_names():
            getattr(target, name).zero_()
        target.load_sampling_state_dict(state)
        for name in source._sampling_tensor_names():
            torch.testing.assert_close(getattr(source, name), getattr(target, name))
        self.assertEqual(target._global_sim_step, source._global_sim_step)
        self.assertEqual(target._motion_metrics_step, source._motion_metrics_step)
        source._assign_motion(source._all_env_ids)
        target._assign_motion(target._all_env_ids)
        torch.testing.assert_close(source.adaptive_weights, target.adaptive_weights)
        # Saving must not alias mutable live CPU statistics.
        self.assertFalse(torch.equal(state["tensors"]["motion_assigned_counts"], source.motion_assigned_counts))

    def test_incompatible_or_corrupt_state_does_not_partially_restore(self):
        for corruption in ("files", "bins", "nan"):
            with self.subTest(corruption=corruption):
                target = make_command()
                state = copy.deepcopy(target.sampling_state_dict())
                if corruption == "files":
                    state["signature"]["motion_files"].reverse()
                elif corruption == "bins":
                    state["signature"]["bin_counts"][0] += 1
                else:
                    state["tensors"]["bin_tracking_steps"][0, 0] = float("nan")
                target.motion_avg_survival_time.zero_()
                with self.assertRaises(ValueError):
                    target.load_sampling_state_dict(state)
                self.assertEqual(target.motion_avg_survival_time.tolist(), [0.0, 0.0])

    def test_resume_resamples_without_recording_a_spurious_failure(self):
        command = make_command()
        command.cfg.play_mode = False
        command.start_time_steps = torch.zeros(2, dtype=torch.long)
        command._episode_start_frames = torch.zeros(2, dtype=torch.long)
        command._adaptive_sampling = lambda ids: command.time_steps.fill_(17)
        command._resample_normal_command = Mock()
        samples = command.motion_sample_counts.clone()
        failures = command.bin_failed_counts.clone()
        assigned = command.motion_assigned_counts.sum().item()
        command.resample_after_checkpoint_load()
        torch.testing.assert_close(command.motion_sample_counts, samples)
        torch.testing.assert_close(command.bin_failed_counts, failures)
        self.assertEqual(command.motion_assigned_counts.sum().item(), assigned + 2)
        self.assertEqual(command.start_time_steps.tolist(), [17, 17])
        self.assertEqual(command._episode_start_frames.tolist(), [17, 17])
        self.assertEqual(command._resample_normal_command.call_count, 1)

    def test_runner_saves_loads_and_accepts_legacy_checkpoints(self):
        command = make_command()
        command._reset_motion_reference = Mock()
        env = _Environment()
        env.common_step_counter = 234567
        env.command_manager = SimpleNamespace(get_term=lambda name: command)
        runner = _runner(env)
        runner.logger_type = "tensorboard"
        runner.current_learning_iteration = 8000
        runner.alg.policy.register_parameter("weight", torch.nn.Parameter(torch.ones(1)))
        runner.alg.actor_optimizer = torch.optim.Adam(runner.alg.policy.parameters())
        runner.alg.critic_optimizer = torch.optim.Adam(runner.alg.policy.parameters())
        runner.alg.extra_state_dict = lambda: {}
        runner.alg.load_extra_state_dict = lambda state: None
        expected = command.motion_avg_survival_time.clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            runner.save(path)
            command.motion_avg_survival_time.zero_()
            env.common_step_counter = 0
            runner.load(path)
            torch.testing.assert_close(command.motion_avg_survival_time, expected)
            self.assertEqual(env.common_step_counter, 234567)
            self.assertEqual(command._global_sim_step, 200000)
            self.assertEqual(command._reset_motion_reference.call_count, 1)
            self.assertFalse(command._env_bin_steps.any())
            self.assertTrue((command._last_jitter_global_step == 200000).all())
            state = torch.load(path, weights_only=False)
            incompatible = copy.deepcopy(state)
            incompatible["motion_sampling_state"]["signature"]["motion_files"].reverse()
            torch.save(incompatible, path)
            command.motion_avg_survival_time.zero_()
            runner.load(path)
            self.assertEqual(command.motion_avg_survival_time.tolist(), [0.0, 0.0])
            self.assertEqual(command._reset_motion_reference.call_count, 1)
            del state["motion_sampling_state"]
            del state["env_common_step_counter"]
            torch.save(state, path)
            runner.load(path)
            self.assertEqual(env.common_step_counter, 16000)
            self.assertEqual(command._global_sim_step, 16000)
            self.assertEqual(command._reset_motion_reference.call_count, 1)


if __name__ == "__main__":
    unittest.main()
