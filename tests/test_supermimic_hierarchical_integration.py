r"""用途：
Pre-reset physical sampler statistics, task isolation, and compact storage.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_hierarchical_integration.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    length,start,max_steps,steps：动作总帧数、起始帧、回合步数上限、实际执行步数。由 pytest 自动枚举，不是 CLI 参数。
"""

from math import ceil
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from whole_body_tracking.supermimic.learning.sampling import HierarchicalSampler
from whole_body_tracking.supermimic.task_config.sampling import HierarchicalSamplingCfg
from whole_body_tracking.tasks.supermimic import mdp, recovery_mdp
from whole_body_tracking.tasks.supermimic.env_cfg import A3USuperMimicEnvCfg
from whole_body_tracking.tasks.supermimic.gmt_env_cfg import (
    A3UGmtSuperMimicEnvCfg,
    A3UGmtSuperMimicFallRecoveryEnvCfg,
    A3UGmtSuperMimicTerrainEnvCfg,
)
from whole_body_tracking.tasks.supermimic.terrain_env_cfg import A3USuperMimicTerrainEnvCfg


def command_fixture(*, lengths=(351, 151), starts=(99, 0), max_steps=50):
    command = object.__new__(mdp.SuperMimicMotionCommand)
    count = len(starts)
    sampling = HierarchicalSamplingCfg(warmup_s=0, ramp_s=0)
    command.cfg = SimpleNamespace(play_mode=False, evaluation=False, sampling=sampling)
    command._env = SimpleNamespace(
        num_envs=count, device="cpu", step_dt=0.02, max_episode_length=max_steps,
        supermimic_math=SimpleNamespace(max_step_reward=0.14),
        termination_manager=SimpleNamespace(terminated=torch.zeros(count, dtype=torch.bool)),
    )
    command.max_episode_steps = max_steps
    command.motion_lengths = torch.tensor(lengths)
    command.motion_indices = torch.arange(count) % len(lengths)
    command.time_steps = torch.tensor(starts)
    command.start_time_steps = command.time_steps.clone()
    command._episode_start_frames = command.time_steps.clone()
    command._all_env_ids = torch.arange(count)
    command.return_sampler = HierarchicalSampler(
        command.motion_lengths, 50.0, cfg=sampling, min_remaining_steps=50
    )
    command.return_sampler.advance()
    command.start_bin = command.return_sampler.bins(command.motion_indices, command.time_steps)
    command.return_lengths = torch.zeros(count, dtype=torch.long)
    command.episode_return = torch.zeros(count)
    command.discounted_return = torch.zeros(count)
    command.failed = torch.zeros(count, dtype=torch.bool)
    command._global_sim_step = 1
    command.fresh_reset = torch.zeros(count, dtype=torch.bool)
    command._init_sampling_accumulators()
    return command


def record_step(command, *, error=None, height=None, failed=None, valid=None):
    count = len(command.motion_indices)
    error = torch.full((count,), 0.1) if error is None else torch.as_tensor(error)
    height = torch.full((count,), 0.02) if height is None else torch.as_tensor(height)
    failed = torch.zeros(count, dtype=torch.bool) if failed is None else torch.as_tensor(failed)
    valid = torch.ones(count, dtype=torch.bool) if valid is None else torch.as_tensor(valid)
    command._env.supermimic_transition = dict(
        motion=command.motion_indices.clone(), frame=command.time_steps.clone(),
        terminated=failed.clone(), physics_valid=valid.clone(),
    )
    command._env.supermimic_tracking_metrics = dict(error_body_pos=error, error_anchor_z=height)
    command.record_return(torch.full((count,), 0.14))


def test_gmt_variants_enable_sampler_without_mutating_legacy_or_other_instances():
    configs = [A3UGmtSuperMimicEnvCfg(), A3UGmtSuperMimicTerrainEnvCfg(), A3UGmtSuperMimicFallRecoveryEnvCfg()]
    for cfg in configs:
        assert isinstance(cfg.commands.motion.sampling, HierarchicalSamplingCfg)
        assert cfg.commands.motion.reset_min_remaining_s == 1.0
        assert cfg.commands.motion.motion_freq_jitter_prob == 0.0
        assert cfg.commands.motion.difficulty_power == 0.0  # parent PPO statistics stay disabled
    configs[0].commands.motion.sampling.difficulty_power = 0.0
    assert configs[1].commands.motion.sampling.difficulty_power == 2.0
    assert configs[2].commands.motion.sampling.difficulty_power == 2.0
    assert A3USuperMimicEnvCfg().commands.motion.sampling is None
    assert A3USuperMimicTerrainEnvCfg().commands.motion.sampling is None


def test_accumulator_size_depends_on_episode_horizon_not_longest_clip():
    command = command_fixture(lengths=(10_000_001, 151), max_steps=500)
    expected = ceil(command.max_episode_steps / command.return_sampler.bin_steps) + 2
    assert command._sampler_bin_error_sum.shape == (2, expected)
    assert command._sampler_bin_steps.shape == (2, expected)


def test_disabled_timeout_tracks_full_clip_beyond_nominal_episode_horizon():
    command = command_fixture(lengths=(801,), starts=(0,), max_steps=500)
    command._env.cfg = SimpleNamespace(terminations=SimpleNamespace(time_out=None))
    command._init_sampling_accumulators()
    command.return_sampler.motion_survival_ratio.fill_(1.0)
    for _ in range(800):
        record_step(command)
        command.time_steps += 1
    command._flush_returns(torch.tensor([0]))
    torch.testing.assert_close(command.return_sampler.bin_tracking_steps, torch.full((8,), 100.0))
    torch.testing.assert_close(command.return_sampler.motion_survival_ratio, torch.ones(1))


def test_boundary_step_uses_source_bin_and_selective_flush_does_not_leak():
    command = command_fixture()
    record_step(command, error=[0.1, 0.2], height=[0.02, 0.04])
    command.time_steps += 1
    record_step(command, error=[0.3, 0.4], height=[0.06, 0.08])
    # Source frames 99 and 100 straddle the bin boundary. Targets 100/101
    # must not move both transition statistics into the second bin.
    torch.testing.assert_close(command._sampler_bin_steps[0, :2], torch.ones(2))
    torch.testing.assert_close(command._sampler_bin_error_sum[0, :2], torch.tensor([0.12, 0.36]))
    other = command._sampler_bin_error_sum[1].clone()
    command._flush_returns(torch.tensor([0]))
    torch.testing.assert_close(command.return_sampler.bin_tracking_steps[:2], torch.ones(2))
    torch.testing.assert_close(command.return_sampler.bin_tracking_error[:2], torch.tensor([0.12, 0.36]))
    assert not command._sampler_bin_steps[0].any()
    torch.testing.assert_close(command._sampler_bin_error_sum[1], other)
    assert command.return_lengths.tolist() == [0, 2]
    snapshot = command.return_sampler.state_dict()
    command._flush_returns(torch.tensor([0]))  # repeated manager reset must not double-count
    for name, value in snapshot.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(command.return_sampler.state_dict()[name], value)


def test_captured_failure_and_invalid_physics_survive_manager_reset():
    command = command_fixture(starts=(0, 0))
    record_step(command, failed=[True, False], valid=[False, True])
    # The live manager disagrees with the frozen transition. Capture wins.
    command._env.termination_manager.terminated.zero_()
    assert command.failed.tolist() == [True, False]
    assert command._sampler_bin_steps[0].sum() == 0
    assert command._sampler_bin_steps[1].sum() == 1
    command._flush_returns(torch.tensor([0, 1]))
    assert command.return_sampler.bin_failed_counts[0] > 0
    assert command.return_sampler.bin_tracking_steps[0] == 0
    assert torch.isfinite(command.return_sampler.probabilities()).all()


def test_episode_crossing_warmup_excludes_cold_start_tracking_errors():
    command = command_fixture(starts=(0, 0))
    command.return_sampler.sim_steps = 0
    record_step(command, error=[0.9, 0.9], height=[0.0, 0.0])
    command.return_sampler.advance()
    command.time_steps += 1
    record_step(command, error=[0.1, 0.2], height=[0.02, 0.04])
    command._flush_returns(torch.tensor([0, 1]))
    starts = command.return_sampler.offsets[:-1]
    torch.testing.assert_close(command.return_sampler.bin_tracking_steps[starts], torch.ones(2))
    torch.testing.assert_close(command.return_sampler.bin_tracking_error[starts], torch.tensor([0.12, 0.24]))


def test_physical_error_cap_and_nonfinite_mask_keep_statistics_finite():
    command = command_fixture(starts=(0, 0))
    record_step(command, error=[10.0, float("nan")], height=[2.0, 0.0])
    command._flush_returns(torch.tensor([0, 1]))
    starts = command.return_sampler.offsets[:-1]
    torch.testing.assert_close(command.return_sampler.bin_tracking_steps[starts], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(command.return_sampler.bin_tracking_error[starts], torch.tensor([1.0, 0.0]))
    assert torch.isfinite(command.return_sampler.probabilities()).all()


@pytest.mark.parametrize("length,start,max_steps,steps", [(351, 20, 2, 2), (53, 50, 500, 2)])
def test_successful_timeout_and_clip_end_get_full_achievable_survival(length, start, max_steps, steps):
    command = command_fixture(lengths=(length,), starts=(start,), max_steps=max_steps)
    command.return_sampler.motion_survival_ratio.fill_(1.0)
    for _ in range(steps):
        record_step(command)
        command.time_steps += 1
    command._flush_returns(torch.tensor([0]))
    torch.testing.assert_close(command.return_sampler.motion_survival_ratio, torch.ones(1))


def test_play_does_not_update_sampler_or_episode_buffers():
    command = command_fixture()
    command.cfg.play_mode = True
    record_step(command)
    command._flush_returns(torch.tensor([0, 1]))
    assert not command.return_lengths.any()
    assert not command._sampler_bin_steps.any()
    before = command.return_sampler.sim_steps
    with patch.object(command, "_refresh_motion_cache"):
        command._update_command()
    assert command.return_sampler.sim_steps == before


def test_real_step_advances_sampler_once_and_preserves_reset_first_frame():
    command = command_fixture()
    command.fresh_reset[1] = True
    before = command.return_sampler.sim_steps
    with patch.object(command, "_refresh_motion_cache"):
        command._update_command()
    assert command.return_sampler.sim_steps == before + 1
    assert command.time_steps.tolist() == [100, 0]


def test_recovery_frame_adjustment_is_used_as_accumulator_origin():
    command = command_fixture(lengths=(351,), starts=(290,))
    command.recovery = SimpleNamespace(force=True, grace_steps=lambda dt: 150)
    command.recovering = torch.zeros(1, dtype=torch.bool)
    # Real recovery reset can move a late sampled frame earlier to leave room
    # for the grace interval. Its finalized start bin must own the next samples.
    recovery_mdp.FlatRecoveryMotionCommand._reset_frames(command, torch.tensor([0]))
    assert command.time_steps[0] < 290
    record_step(command)
    assert command._sampler_bin_steps[0, 0] == 1
    assert command._sampler_bin_steps.sum() == 1

