r"""用途：
Native-pool integration with the real GMT command, without a simulator.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_native_pool_integration.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from test_motion_pool import make_catalogue, make_command, write_motion
from whole_body_tracking.tasks.tracking.a3u_env import A3UTrackingEnv, ManagerBasedRLEnv
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.rsl_rl.modules.normalizer import EmpiricalNormalization
from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from whole_body_tracking.utils.motion_catalog import build_catalogue, write_catalogue


def native(index, **overrides):
    values = dict(pool_sampling_strategy="s0_native", max_motions_per_rank=4,
                  max_frames_per_rank=2000, pool_interval_iterations=2,
                  native_sync_interval_iterations=3)
    values.update(overrides)
    return make_command(index, **values)


def test_native_pool_resets_every_environment_and_preserves_separate_statistics(tmp_path):
    command = native(make_catalogue(tmp_path, n=20))
    command.motion_indices[:] = torch.tensor([0, 1, 0])
    command.time_steps[:] = torch.tensor([2, 3, 4])
    before_failures = command.native_sampler.failures.clone()
    command.bin_failed_counts.fill_(7)
    command.motion_assigned_counts.fill_(9)
    old_ids = command.pool_plan.global_indices
    command._env_bin_steps.fill_(2)
    command._env_bin_error_sum.fill_(.2)
    assert not command.prepare_iteration(1)
    assert command.prepare_iteration(2)
    assert command._pool_reset_env_ids is None
    assert command._pool_reset_pending
    assert command.time_steps.eq(0).all()
    assert command.motion_indices.eq(0).all()
    torch.testing.assert_close(command.native_sampler.failures, before_failures)
    for global_id in old_ids:
        assert command._sampling_state_cache[global_id]["bin_failed_counts"].eq(7).all()
        assert command._sampling_state_cache[global_id]["motion_assigned_counts"] == 9
    assert sum(float(command._sampling_state_cache[i]["motion_tracking_steps"]) for i in old_ids) > 0
    # The artificial reset must not be mistaken for failed motion episodes.
    command._update_bin_failed_counts(torch.arange(command.num_envs))
    assert command.motion_fail_counts.eq(0).all()


def test_environment_step_uses_reference_identity_from_before_auto_reset(tmp_path):
    command = native(make_catalogue(tmp_path, n=20))
    command.motion_indices[:] = torch.tensor([0, 1, 0])
    command.time_steps[:] = torch.tensor([2, 3, 4])
    old_global = command._resident_global_ids[command.motion_indices].clone()
    old_bins = command.native_sampler.bin_offsets[old_global]
    before = command.native_sampler.failures.clone()
    env = object.__new__(A3UTrackingEnv)
    env.command_manager = SimpleNamespace(get_term=lambda _: command)
    terminated = torch.tensor([True, False, False])
    timeout = torch.tensor([False, True, False])

    def automatic_reset(action):
        command.motion_indices[:] = 2
        command.time_steps[:] = 0
        return {}, torch.zeros(3), terminated, timeout, {}

    with patch.object(ManagerBasedRLEnv, "step", side_effect=automatic_reset):
        env.step(torch.zeros(3, 2))
    expected = before.clone()
    expected[old_bins[0]] += 1
    torch.testing.assert_close(command.native_sampler.failures, expected)
    assert command._sampling_step_counts.sum() == 3
    # Neither a true failure nor a timeout changes GMT counters through this
    # separate native hook; GMT has its own reset-time update path.
    assert command.bin_failed_counts.eq(0).all()


def test_native_checkpoint_restores_mid_pool_and_next_draw_at_boundary(tmp_path):
    index = make_catalogue(tmp_path, n=25)
    source = native(index)
    source.native_sampler.update([0, 2, 7], [1, 2, 3], [False, True, True])
    source.bin_failed_counts.fill_(5)
    assert source.prepare_iteration(2)
    source._pool_reset_pending = False
    with torch.inference_mode():
        source.motion_assigned_counts.fill_(11)
    state = source.sampling_checkpoint_state()
    restored = native(index)
    assert restored.validate_pool_checkpoint(state["contract"])
    restored.restore_sampling_checkpoint(state)
    restored.mark_resumed()
    assert restored.prepare_iteration(3)
    assert restored.pool_plan == source.pool_plan
    torch.testing.assert_close(restored.motion_assigned_counts, source.motion_assigned_counts)
    assert torch.equal(restored.native_sampler.generator.get_state(), source.native_sampler.generator.get_state())
    # Epoch 2 starts at iteration 4. A sidecar saved at iteration 3 contains the
    # prior epoch's pool and POST-draw RNG, so each path must draw exactly once.
    boundary_state = source.sampling_checkpoint_state()
    boundary = native(index)
    boundary.restore_sampling_checkpoint(boundary_state)
    boundary.mark_resumed()
    assert source.prepare_iteration(4)
    assert restored.prepare_iteration(4)
    assert boundary.prepare_iteration(4)
    assert source.pool_plan == restored.pool_plan == boundary.pool_plan
    torch.testing.assert_close(source.native_sampler.visits, boundary.native_sampler.visits)
    torch.testing.assert_close(source.native_sampler.failures, boundary.native_sampler.failures)
    assert torch.equal(source.native_sampler.generator.get_state(), boundary.native_sampler.generator.get_state())


def test_changed_catalogue_and_group_config_request_sampler_rebuild(tmp_path):
    index = make_catalogue(tmp_path / "old", n=20)
    original = native(index)
    state = original.pool_checkpoint_state()
    changed = native(make_catalogue(tmp_path / "new", n=21))
    assert changed.validate_pool_checkpoint(state) is False
    assert changed.native_sampler.visits.eq(1).all()
    assert changed.native_sampler.failures.eq(1).all()
    config = tmp_path / "weights.yaml"
    config.write_text("directory_weights: {}\ncategory_weights: null\n")
    unchanged = native(index, sampling_config=str(config))
    assert unchanged.validate_pool_checkpoint(state)
    assert unchanged.validate_pool_checkpoint(dict(state, sampling_hash="different weights")) is False
    # A changed configuration does not reject the model or demand matching data.
    changed.mark_resumed()
    assert changed.prepare_iteration(10000)


def test_sidecar_snapshot_is_independent_and_rebuild_clears_sampling_state(tmp_path):
    command = native(make_catalogue(tmp_path, n=20))
    command.native_sampler.update([0], [1], [True])
    command._sampling_step_counts.fill_(17)
    command._sampling_draw_counts.fill_(13)
    command.bin_failed_counts.fill_(3)
    state = command.sampling_checkpoint_state()
    command._sampling_step_counts.zero_()
    command._sampling_draw_counts.zero_()
    assert state["steps"].eq(17).all()
    assert state["draws"].eq(13).all()
    command.rebuild_sampling_state()
    assert command._sampling_state_cache == {}
    assert command.native_sampler.visits.eq(1).all()
    assert command.native_sampler.failures.eq(1).all()
    assert command._resume_full_reset
    assert command.prepare_iteration(9)
    assert command.bin_failed_counts.eq(0).all()
    assert command.motion_assigned_counts.eq(0).all()


def test_runner_missing_native_sidecar_keeps_ppo_optimizer_and_normalization(tmp_path):
    command = native(make_catalogue(tmp_path / "data", n=20))
    command.native_sampler.failures.fill_(123)
    actor = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-5)
    critic = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)
    actor_state, critic_state = actor.state_dict(), critic.state_dict()
    actor_state["param_groups"][0]["lr"] = 7e-5
    norm = EmpiricalNormalization(1)
    norm._mean.fill_(3.5)
    state = {
        "model_state_dict": {}, "actor_optimizer_state_dict": actor_state,
        "critic_optimizer_state_dict": critic_state, "iter": 7301, "infos": None,
        "motion_pool": command.pool_checkpoint_state(), "obs_norm_state_dict": {},
        "privileged_obs_norm_state_dict": norm.state_dict(),
    }
    checkpoint = tmp_path / "model.pt"
    torch.save(state, checkpoint)  # Deliberately omit its rank-local sidecar.
    runner = object.__new__(OnPolicyRunner)
    runner.device, runner.num_steps_per_env, runner.disable_logs = "cpu", 24, True
    runner.empirical_normalization = True
    runner.obs_normalizer = torch.nn.Identity()
    runner.privileged_obs_normalizer = EmpiricalNormalization(1)
    runner.alg = SimpleNamespace(
        actor_optimizer=actor, critic_optimizer=critic, rnd=None,
        learning_rate=2e-5, critic_learning_rate=3e-4,
        policy=SimpleNamespace(load_state_dict=lambda _: True), load_extra_state_dict=lambda _: None,
    )
    runner.env = SimpleNamespace(common_step_counter=0,
        command_manager=SimpleNamespace(active_terms=["motion"], get_term=lambda _: command))
    runner.load(str(checkpoint))
    assert runner.current_learning_iteration == 7301
    assert runner.alg.learning_rate == 7e-5
    assert runner.privileged_obs_normalizer._mean.item() == 3.5
    assert command.native_sampler.failures.eq(1).all()
    assert command.native_sampler.visits.eq(1).all()
    assert command._resume_full_reset
    assert command._global_sim_step == 7301 * 24


def test_full_resident_native_pool_does_not_rotate(tmp_path):
    command = native(make_catalogue(tmp_path, n=3))
    assert command.native_sampler.full_resident
    assert not command.prepare_iteration(2)
    assert not command.prepare_iteration(3)  # Still reaches the sync schedule.
    assert command._last_sampler_sync_iteration == 3


def test_duplicate_multiplicity_is_applied_once_to_gmt_clip_probabilities(tmp_path):
    command = native(make_catalogue(tmp_path, n=20))
    assert command.num_motions >= 2
    multiplicities = torch.arange(1, command.num_motions + 1, dtype=torch.float32)
    command._resident_multiplicities.copy_(multiplicities)
    gmt = MotionCommand._clip_sampling_terms(command)["weights"]
    expected = gmt * multiplicities
    expected /= expected.sum()
    torch.testing.assert_close(command._clip_sampling_terms()["weights"], expected)


def test_random_starts_stay_in_selected_bins_and_v0_keeps_left_boundary(tmp_path):
    for i, frames in enumerate([103, 2, 51]):
        write_motion(tmp_path / f"{i}.npz", frames)
    index = tmp_path / "index.json"
    write_catalogue(build_catalogue(tmp_path), index)
    command = native(index, adaptive_bin_duration_s=.1)
    command.motion_indices[:] = torch.arange(3)
    counts = command.bin_counts
    bins = torch.tensor([int(counts[0]) - 1, 0, int(counts[2]) // 2])
    lower = (bins * command.motion_lengths + counts - 1) // counts
    upper = ((bins + 1) * command.motion_lengths + counts - 1) // counts
    samples = []
    with patch("torch.multinomial", return_value=bins[:, None]):
        for _ in range(30):
            command._adaptive_sampling(torch.arange(3))
            sample = command.time_steps.clone()
            assert ((sample >= lower) & (sample < upper)).all()
            assert torch.equal(sample * counts // command.motion_lengths, bins)
            samples.append(sample)
        assert torch.stack(samples)[:, 1].unique().numel() == 2
        command.cfg.adaptive_random_start_within_bin = False
        command._adaptive_sampling(torch.arange(3))
        torch.testing.assert_close(command.time_steps, lower)
