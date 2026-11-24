r"""用途：
Recovery reward, reset, grace-boundary and invalid-transition regressions.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_recovery.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    fall_recovery：是否启用跌倒恢复。由 pytest 自动枚举，不是 CLI 参数。
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch
from dataclasses import asdict

import pytest
import torch

from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_inv, rotate
from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.mdp.passive_kinematics import PassiveA3UKinematics
from whole_body_tracking.supermimic.mdp.recovery import (
    RecoveryConfig, RecoveryTrackingMath, fallen_orientation, recovery_start_frames, restore_recovery_contract,
)
from whole_body_tracking.tasks.supermimic import passive_mdp, recovery_mdp


def fixture(count=2, config=None, *, fall_recovery=True):
    kin = PassiveA3UKinematics()
    layout = GmtStateLayout(33, 14, active_joints=29, mass_bodies=34)
    midpoint, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
    math_type = RecoveryTrackingMath if fall_recovery else GmtTrackingMath
    options = {"recovery": config} if fall_recovery else {}
    math = math_type(layout, torch.zeros(33), midpoint - 0.9 * half, midpoint + 0.9 * half,
                     kinematics=kin, **options)
    root = torch.zeros(count, 13)
    root[:, 2], root[:, 6] = 1, 1
    state = layout.pack(torch.zeros(count, 33), torch.zeros(count, 33), root, torch.zeros(count, 29))
    context = torch.zeros(count, layout.context_dim)
    context[:, 0] = 0.75
    return math, state, context


def test_recovery_reward_only_replaces_positive_tracking_terms_until_close():
    math, state, context = fixture()
    fallen = state.clone()
    math.layout.unpack(fallen)[2][:, 3:7] = quat_exp(torch.tensor([[torch.pi / 2, 0, 0]]).expand(2, -1))
    action = torch.ones(2, 29) * 0.3
    regular = GmtTrackingMath.reward_terms(math, state, action, fallen, state, context)
    terms = math.reward_terms(state, action, fallen, state, context, recovering=torch.tensor([True, False]))
    anchor, target = math.anchor(fallen), math.anchor(state)
    gravity = rotate(quat_inv(anchor[:, 3:7]), torch.tensor([0., 0., 1.]))
    target_gravity = rotate(quat_inv(target[:, 3:7]), torch.tensor([0., 0., 1.]))
    height_reward = 0.02 * 0.5 * torch.exp(-(anchor[:, 2] - target[:, 2]).square() / 0.6**2)
    gravity_reward = 0.02 * 0.25 * (1 + (gravity * target_gravity).sum(-1))
    torch.testing.assert_close(terms["motion_global_root_pos"][0], height_reward[0])
    torch.testing.assert_close(terms["motion_global_root_ori"][0], gravity_reward[0])
    for key in ("motion_body_pos", "motion_body_ori", "motion_body_lin_vel", "motion_body_ang_vel"):
        assert terms[key][0] == 0
    for key in terms:
        torch.testing.assert_close(terms[key][1], regular[key][1])
    for key in ("action_rate_l2", "joint_limit"):
        torch.testing.assert_close(terms[key], regular[key])
    # The episode label persists, but standing close to reference enables every
    # original term. Falling again re-enters the same get-up reward.
    recovered = math.reward_terms(state, action, state, state, context, recovering=torch.ones(2, dtype=torch.bool))
    expected = GmtTrackingMath.reward_terms(math, state, action, state, state, context)
    for key in expected:
        torch.testing.assert_close(recovered[key], expected[key])


def test_grace_uses_pretransition_step_and_recovery_keeps_absolute_termination():
    math, state, _ = fixture(3)
    down = state.clone()
    math.layout.unpack(down)[2][:, 2] = 0.05
    recovery = torch.tensor([True, True, False])
    steps = torch.tensor([149, 150, 149])
    assert math.terminated(down, state, recovery, steps).tolist() == [False, True, True]
    continuation = math.continuation(down, state, recovery, steps)
    assert continuation[0] == 1
    assert continuation[1] < 0.01
    assert continuation[2] < 0.01
    # Absolute upright height can be fine even if the reference is far above it.
    target = state.clone()
    math.layout.unpack(target)[2][:, 2] += 1
    assert not math.terminated(state, target, torch.ones(3, dtype=torch.bool), steps).any()
    assert math.terminated(state, target).all()


def test_recovery_continuation_and_reward_have_finite_gradients():
    math, state, context = fixture()
    next_state = state.clone()
    math.layout.unpack(next_state)[2][:, 2] -= 0.4
    next_state.requires_grad_()
    rec = torch.ones(2, dtype=torch.bool)
    terms = math.reward_terms(state, torch.zeros(2, 29), next_state, state, context, recovering=rec)
    alive = math.continuation(next_state, state, rec, torch.tensor([150, 151]))
    (sum(terms.values()) + alive).sum().backward()
    assert torch.isfinite(next_state.grad).all()
    assert next_state.grad.abs().sum() > 0


def test_compiled_imagination_recovery_broadcasts_episode_labels_over_horizon():
    math, state, context = fixture()
    states = state[None].repeat(3, 1, 1)
    next_states = states.clone()
    math.layout.unpack(next_states)[2][..., 2] = .05
    actions = torch.zeros(3, 2, 29)
    contexts = context[None].expand(3, -1, -1)
    recovery = torch.tensor([True, False])
    steps = torch.tensor([[149, 149], [150, 150], [151, 151]])
    reward = torch.compile(math.reward_terms, backend="eager", fullgraph=True)
    continuation = torch.compile(math.continuation, backend="eager", fullgraph=True)
    expected = math.reward_terms(states, actions, next_states, states, contexts, recovering=recovery)
    actual = reward(states, actions, next_states, states, contexts, recovering=recovery)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    actual_alive = continuation(next_states, states, recovering=recovery, episode_step=steps)
    torch.testing.assert_close(actual_alive, math.continuation(next_states, states, recovery, steps))
    assert actual_alive[0, 0] == 1 and actual_alive[1, 0] < .01


def test_fallen_orientation_bounds_and_short_clip_start_rule():
    torch.manual_seed(12)
    orientation = fallen_orientation(1024, device="cpu")
    up = rotate(orientation, torch.tensor([0., 0., 1.]))[:, 2]
    assert (up.abs() <= torch.sin(torch.tensor(torch.pi / 12)) + 1e-6).all()
    frames = recovery_start_frames(torch.tensor([290, 90, 290]), torch.tensor([300, 100, 300]),
                                   torch.tensor([True, True, False]), 150)
    assert frames.tolist() == [149, 0, 290]


def test_playback_restores_mechanics_without_silently_restoring_fallen_starts():
    cfg = SimpleNamespace(passive_foot=True, fall_recovery=True, recovery_probability=0.0, recovery_force=False)
    trained = RecoveryConfig(probability=.42, force=True, grace_s=4.0, height_std=.4, upright_min=.8)
    contract = dict(passive_foot=True, fall_recovery=True, recovery=asdict(trained))
    restore_recovery_contract(cfg, contract)
    assert cfg.recovery_probability == 0.0 and cfg.recovery_force is False
    assert (cfg.recovery_grace_s, cfg.recovery_height_std, cfg.recovery_upright_min) == (4., .4, .8)
    cfg.recovery_force = True
    restore_recovery_contract(cfg, contract, ["env.recovery_force=true"])
    assert cfg.recovery_force is True
    cfg.recovery_grace_s = 5.0
    with pytest.raises(ValueError, match="trained recovery contract"):
        restore_recovery_contract(cfg, contract, ["env.recovery_grace_s=5.0"])
    restore_recovery_contract(cfg, contract, training_randomization=True)
    assert cfg.recovery_probability == .42 and cfg.recovery_force is True
    untouched = SimpleNamespace()
    restore_recovery_contract(untouched, dict(task="Tracking-Terrain-A3U-SuperMimic-gmt-v0"))
    assert vars(untouched) == {}
    ordinary = SimpleNamespace(passive_foot=True, fall_recovery=False)
    restore_recovery_contract(ordinary, dict(passive_foot=True, fall_recovery=False))
    assert vars(ordinary) == dict(passive_foot=True, fall_recovery=False)
    with pytest.raises(ValueError, match="dedicated fall-recovery task"):
        restore_recovery_contract(ordinary, contract)
    with pytest.raises(ValueError, match="dedicated fall-recovery task"):
        restore_recovery_contract(cfg, dict(passive_foot=True, fall_recovery=False))
    with pytest.raises(ValueError, match="recovery metadata"):
        restore_recovery_contract(ordinary, dict(passive_foot=True, recovery=asdict(trained)))
    with pytest.raises(ValueError, match="complete recovery configuration"):
        restore_recovery_contract(cfg, dict(passive_foot=True, fall_recovery=True, recovery={"grace_s": 4.0}))


@pytest.mark.parametrize("fall_recovery", [False, True])
def test_reset_selects_frame_before_reading_pose_and_places_collision_on_ground(fall_recovery):
    math, state, _ = fixture(fall_recovery=fall_recovery)
    command_type = recovery_mdp.FlatRecoveryMotionCommand if fall_recovery else passive_mdp.PassiveMotionCommand
    command = object.__new__(command_type)
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.02)
    command._env = env
    command.cfg = SimpleNamespace(play_mode=False, reset_hard_limits=True, pose_range={}, velocity_range={},
                                  joint_position_range=(.1, .1))
    if fall_recovery:
        command.recovery = RecoveryConfig(probability=1)
        command.recovering = torch.zeros(2, dtype=torch.bool)
    command.motion_indices = torch.zeros(2, dtype=torch.long)
    command.motion_lengths = torch.tensor([300])
    command.time_steps = torch.tensor([290, 295])
    command.start_bin = torch.zeros(2, dtype=torch.long)
    command.start_time_steps = command.time_steps.clone()
    command._episode_start_frames = command.time_steps.clone()
    command._env_origins = torch.tensor([[10., 0, 0], [0., 10, 0]])
    command.return_sampler = SimpleNamespace(bins=lambda motion, frame: frame // 50)
    command._refresh_motion_cache = Mock()

    def frames(motion, frame, length):
        sample = state.clone()
        math.layout.unpack(sample)[2][:, 0] = frame.float() * 0.1
        return sample[:, None], torch.ones(2, 1, dtype=torch.bool)

    command.reference_bank = SimpleNamespace(layout=math.layout, kinematics=math.kinematics, frames=Mock(side_effect=frames))
    limits = torch.stack((math.kinematics.q_lo, math.kinematics.q_hi), -1).expand(2, -1, -1)
    command.robot = SimpleNamespace(data=SimpleNamespace(joint_pos_limits=limits),
                                    write_joint_state_to_sim=Mock(), write_root_state_to_sim=Mock())
    with patch.object(recovery_mdp.gmt_mdp, "reset_calibration", create=True) as calibration:
        command._resample_normal_command(torch.arange(2))
    calibration.assert_called_once()
    expected_frames = [149, 149] if fall_recovery else [290, 295]
    assert command.time_steps.tolist() == expected_frames
    assert command.start_time_steps.tolist() == expected_frames
    assert command._episode_start_frames.tolist() == expected_frames
    assert command.start_bin.tolist() == ([2, 2] if fall_recovery else [0, 0])
    q, dq = command.robot.write_joint_state_to_sim.call_args.args
    root_com = command.robot.write_root_state_to_sim.call_args.args[0].clone()
    root_com[:, :3] -= command._env_origins
    root = math.kinematics.root_from_com(root_com)
    torch.testing.assert_close(root[:, 0], torch.tensor(expected_frames) * .1)
    if fall_recovery:
        torch.testing.assert_close(math.kinematics.collision_min_z(root, q), torch.full((2,), .01), atol=2e-6, rtol=0)
    else:
        assert not hasattr(command, "recovering") and not hasattr(math, "recovery")
        assert not q[:, 29:].any()
        expected_q = torch.full((2, 29), .1).clamp(math.kinematics.q_lo[:29], math.kinematics.q_hi[:29])
        torch.testing.assert_close(q[:, :29], expected_q)
        torch.testing.assert_close(root[:, 2], torch.ones(2))
        torch.testing.assert_close(root[:, 3:7], torch.tensor([[0., 0., 0., 1.]]).expand(2, -1))
    assert not dq.any() and not root[:, 7:].any()
    assert (q >= math.kinematics.q_lo).all() and (q <= math.kinematics.q_hi).all()
    command.robot.write_root_state_to_sim.assert_called_once()


@pytest.mark.parametrize("fall_recovery", [False, True])
def test_nonfinite_physics_and_action_bypass_grace_without_polluting_replay(fall_recovery):
    math, state, context = fixture(3, fall_recovery=fall_recovery)
    bad = state.clone()
    bad[0, 0] = torch.nan
    env = SimpleNamespace(step_dt=.02, supermimic_math=math,
                          supermimic_action_valid=torch.tensor([True, False, True]))
    env.supermimic_transition = dict(state=state.clone(), context=context)
    if fall_recovery:
        env.supermimic_transition.update(recovering=torch.ones(3, dtype=torch.bool), episode_step=torch.tensor([0, 1, 2]))
    env.action_manager = SimpleNamespace(action=torch.ones(3, 29) * .1)
    command = SimpleNamespace(record_return=Mock())
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    adapter = recovery_mdp if fall_recovery else passive_mdp
    with patch.object(passive_mdp.mdp, "state_observation", return_value=bad), \
         patch.object(adapter, "tracking_math", return_value=math), \
         patch.object(passive_mdp.mdp, "next_reference", return_value=state), \
         patch.object(math, "reward_terms", wraps=math.reward_terms) as reward:
        failed = adapter.fallen(env)
        env.termination_manager = SimpleNamespace(active_terms=["fallen"], get_term=lambda name: failed,
                                                 terminated=failed, time_outs=torch.zeros(3, dtype=torch.bool))
        result = adapter.capture_reward(env)
        assert reward.call_count == 1
    assert failed.tolist() == [True, True, False]
    assert env.supermimic_transition["physics_valid"].tolist() == [False, False, True]
    assert env.supermimic_termination_reasons["physics_invalid"].tolist() == [True, True, False]
    assert result[:2].eq(0).all()
    for value in env.supermimic_tracking_metrics.values():
        assert value[:2].eq(0).all()
    stored = env.supermimic_transition["next_state"]
    assert torch.isfinite(stored).all()
    torch.testing.assert_close(stored[:2, :math.layout.physical_dim], state[:2, :math.layout.physical_dim])
    torch.testing.assert_close(stored[:, math.layout.physical_dim:], env.action_manager.action)
    if not fall_recovery:
        assert "recovering" not in env.supermimic_transition and "episode_step" not in env.supermimic_transition
        assert not any("recovery" in key for key in env.supermimic_termination_reasons)
        assert not any("recovery" in key for key in env.supermimic_tracking_metrics)


def test_ordinary_passive_tracking_terminates_immediately_and_keeps_full_reward():
    math, state, context = fixture(fall_recovery=False)
    assert type(math) is GmtTrackingMath and not hasattr(math, "stand_anchor_z")
    next_state = state.clone()
    math.layout.unpack(next_state)[2][0, 2] -= .4
    env = SimpleNamespace(step_dt=.02, supermimic_math=math)
    env.supermimic_transition = dict(state=state.clone(), context=context)
    env.action_manager = SimpleNamespace(action=torch.zeros(2, 29))
    env.command_manager = SimpleNamespace(get_term=lambda name: SimpleNamespace(record_return=Mock()))
    expected_terms = math.reward_terms(state, env.action_manager.action, next_state, state, context)
    with patch.object(passive_mdp.mdp, "state_observation", return_value=next_state), \
         patch.object(passive_mdp, "tracking_math", return_value=math), \
         patch.object(passive_mdp.mdp, "next_reference", return_value=state):
        failed = passive_mdp.fallen(env)
        assert failed.tolist() == [True, False]  # No 3-second grace even on the first transition.
        env.termination_manager = SimpleNamespace(active_terms=["fallen"], get_term=lambda name: failed,
                                                 terminated=failed, time_outs=torch.zeros(2, dtype=torch.bool))
        passive_mdp.capture_reward(env)
    for name, expected in expected_terms.items():
        torch.testing.assert_close(env.supermimic_reward_terms[name], expected)
    assert set(env.supermimic_termination_reasons) == {"fallen", "root_height", "root_tilt", "physics_invalid"}
    assert "recovering" not in env.supermimic_transition and "episode_step" not in env.supermimic_transition
