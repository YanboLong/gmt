r"""用途：
SONIC reward parity, differentiable motor coordinates and training integration.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_sonic_rewards.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    legacy：是否走历史协议兼容分支。由 pytest 自动枚举，不是 CLI 参数。
    metadata：导出元数据完整程度：缺失、历史版本或完整。由 pytest 自动枚举，不是 CLI 参数。
"""

import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_supermimic_gmt_algorithm import algorithm_fixture
from test_supermimic_gmt_models import gmt_fixture
from test_supermimic_passive_export import passive_checkpoint_fixture
from whole_body_tracking.supermimic.evaluation import ClipResults
from whole_body_tracking.supermimic.exporter import export_checkpoint, load_actor
from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_mul, rotate
from whole_body_tracking.supermimic.runner import EpisodeStatistics, validate_contract
from whole_body_tracking.supermimic.mdp.sonic_rewards import (
    ASSET_DIR, PARALLEL_PAIRS, REWARD_WEIGHTS, SonicRewards, motor_family, restore_reward_configuration,
)
from whole_body_tracking.supermimic.task_config.mdp import SonicRewardsCfg, SuperMimicMdpCfg


def enable(math, *, legacy=False):
    from whole_body_tracking.tasks.supermimic.gmt_env_cfg import A3UGmtSuperMimicEnvCfg

    math.mdp_cfg.sonic = (
        SonicRewardsCfg() if legacy else copy.deepcopy(A3UGmtSuperMimicEnvCfg().mdp.sonic)
    )
    # Deliberately nonuniform parameters expose indexing and calibration bugs.
    math.configure_sonic_rewards(torch.linspace(30, 130, 29), torch.linspace(1, 4, 29), torch.linspace(.1, .7, 29))
    return math.sonic_rewards


def numpy_motor_penalty(torque, velocity, curve):
    knee, end, peak = curve
    limit = np.interp(np.abs(velocity), [0, knee, end], [peak, peak, 0])
    u = np.clip(np.abs(torque) / np.maximum(limit, np.finfo(np.float32).eps), 0, 2)
    return .05 * np.minimum(u, 1)**8 + 5 * np.maximum(u - 1, 0)**2


def numpy_jacobian(name, position):
    with np.load(ASSET_DIR / f"{name}_jacobi.npz") as z:
        p, r, grid = z['pitch_axis'], z['roll_axis'], z['J']
        hi = np.clip(np.searchsorted(p, position[0]), 1, len(p)-1)
        hj = np.clip(np.searchsorted(r, position[1]), 1, len(r)-1)
        wp = np.clip((position[0]-p[hi-1]) / (p[hi]-p[hi-1]), 0, 1)
        wr = np.clip((position[1]-r[hj-1]) / (r[hj]-r[hj-1]), 0, 1)
        return ((1-wp)*((1-wr)*grid[hi-1,hj-1]+wr*grid[hi-1,hj])
                + wp*((1-wr)*grid[hi,hj-1]+wr*grid[hi,hj]))


def test_motor_penalties_match_independent_numpy_mapping_and_reward_curves():
    math, *_ = gmt_fixture()
    reward = enable(math)
    torch.manual_seed(120)
    q, dq, tau = torch.randn(12,29)*.4, torch.randn(12,29)*8, torch.randn(12,29)*45
    serial, parallel = reward.motor_terms(q, dq, tau)
    curves = {motor_family(reward.joint_names[i]): c.numpy()
              for i,c in zip(reward.serial_indices.tolist(), reward.serial_curves)}
    expected_serial, expected_parallel = [], []
    for pos, vel, torque in zip(q.numpy(), dq.numpy(), tau.numpy()):
        expected_serial.append(sum(numpy_motor_penalty(torque[i],vel[i],curves[motor_family(n)])
                                   for i,n in enumerate(reward.joint_names) if motor_family(n)))
        total = 0.
        for name, pitch, roll in PARALLEL_PAIRS:
            ids = [reward.joint_names.index(pitch), reward.joint_names.index(roll)]
            j = numpy_jacobian(name,pos[ids])
            total += numpy_motor_penalty(j.T@torque[ids], np.linalg.solve(j,vel[ids]),
                                        reward.parallel_curve.numpy()).sum()
        expected_parallel.append(total)
    np.testing.assert_allclose(serial.detach(), expected_serial, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(parallel.detach(), expected_parallel, rtol=3e-5, atol=3e-5)


def test_motor_mapping_is_name_based_and_excludes_passive_joints():
    math, *_ = gmt_fixture()
    reward = enable(math)
    order = torch.randperm(29)
    permuted = SonicRewards([reward.joint_names[i] for i in order], math.kinematics.body_names,
                           reward.default_q[order],reward.kp[order],reward.kd[order],reward.action_scale[order])
    q,dq,a,cal = [torch.randn(3,29)*.1 for _ in range(4)]
    tau = reward.requested_torque(q,dq,a,cal)
    ptau = permuted.requested_torque(q[:,order],dq[:,order],a[:,order],cal[:,order])
    torch.testing.assert_close(ptau, tau[:,order])
    for expected,actual in zip(reward.motor_terms(q,dq,tau),permuted.motor_terms(q[:,order],dq[:,order],ptau)):
        torch.testing.assert_close(actual,expected)
    padded_q,padded_dq = torch.cat((q,torch.full((3,4),1e6)),-1),torch.cat((dq,torch.full((3,4),1e6)),-1)
    torch.testing.assert_close(reward.requested_torque(padded_q,padded_dq,a,cal),tau)


def test_pd_request_uses_calibration_and_is_not_effort_clipped():
    math, *_ = gmt_fixture()
    reward = enable(math)
    q,dq,a,cal = [torch.zeros(2,29) for _ in range(4)]
    q[:] = reward.default_q
    a[:,0],dq[:,1],cal[:,2] = 10,2,.01
    tau = reward.requested_torque(q,dq,a,cal)
    expected = torch.zeros_like(tau)
    expected[:,0] = reward.kp[0]*reward.action_scale[0]*10
    expected[:,1] = -reward.kd[1]*2
    expected[:,2] = reward.kp[2]*.01
    torch.testing.assert_close(tau,expected)


def test_three_point_pelvis_frame_and_angular_deadzone_match_035():
    math,_,state,context,_ = gmt_fixture()
    reward = enable(math, legacy=True)
    b = math.bodies(state).detach()
    q,dq,_,_ = math.layout.unpack(state)
    a = torch.zeros_like(q)
    original = reward(q,dq,a,b,b,context[:,1:30])
    torch.testing.assert_close(original['tracking_vr_5point_local'],torch.full((2,),3.))
    # A common world translation/rotation of the robot changes neither its
    # local points nor this reward, without needing to transform the reference.
    moved = b.clone()
    rotation = quat_exp(torch.tensor([.3,-.2,.9]))
    moved[...,:3] = rotate(rotation,moved[...,:3])+torch.tensor([3.,-2.,1.])
    moved[...,3:7] = quat_mul(rotation,moved[...,3:7])
    actual = reward(q,dq,a,moved,b,context[:,1:30])
    torch.testing.assert_close(actual['tracking_vr_5point_local'],original['tracking_vr_5point_local'])
    moved=b.clone()
    moved[:,reward.point_indices[1],0] += .1
    actual=reward(q,dq,a,moved,b,context[:,1:30])
    torch.testing.assert_close(actual['tracking_vr_5point_local'],torch.full((2,),3*np.exp(-1/3)))
    moved[...,10:13]=0
    moved[:,reward.point_indices,10]=torch.tensor([1.5,2.5,3.5])
    actual=reward(q,dq,a,moved,b,context[:,1:30])
    torch.testing.assert_close(actual['anti_shake_ang_vel'],torch.full((2,),-.005*5/3))


def test_gmt_four_point_reward_matches_actual_tracking_function_and_gradients():
    from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import RewardsCfg

    math, _, state, _, _ = gmt_fixture(n=6)
    reward = enable(math)
    term = RewardsCfg().tracking_vr_5point_local
    names = list(math.kinematics.body_names)
    anchor = names.index('torso_Link')
    torch.manual_seed(704)
    nominal = math.bodies(state).detach()
    position = nominal[..., :3].clone().requires_grad_()
    rotation = (torch.randn(6, len(names), 3) * .3).requires_grad_()
    reference_position = (position.detach() + torch.randn_like(position) * .03).requires_grad_()
    reference_rotation = (rotation.detach() + torch.randn_like(rotation) * .06).requires_grad_()
    # Differentiate physical rotations, as the world model/FK do. A free
    # quaternion's radial derivative is not a physically valid orientation:
    # Isaac divides conjugate(q) by ||q||², while shared MDP assumes unit q.
    bodies = torch.cat((position, quat_exp(rotation), nominal[..., 7:]), -1)
    reference = torch.cat((reference_position, quat_exp(reference_rotation), nominal[..., 7:]), -1)
    robot_order, ref_order, math_order = (torch.randperm(len(names)) for _ in range(3))
    # Independently permute simulator rows, reference rows and differentiable
    # FK rows: matching only the standard asset order must not pass this test.
    robot = SimpleNamespace(
        body_names=[names[i] for i in robot_order],
        data=SimpleNamespace(
            body_pos_w=SimpleNamespace(torch=bodies[:, robot_order, :3]),
            body_quat_w=SimpleNamespace(torch=bodies[:, robot_order, 3:7]),
        ),
    )
    command = SimpleNamespace(
        device='cpu', robot=robot,
        cfg=SimpleNamespace(body_names=[names[i] for i in ref_order]),
        body_pos_w=reference[:, ref_order, :3], body_quat_w=reference[:, ref_order, 3:7],
        anchor_pos_w=reference[:, anchor, :3], anchor_quat_w=reference[:, anchor, 3:7],
        robot_anchor_pos_w=bodies[:, anchor, :3], robot_anchor_quat_w=bodies[:, anchor, 3:7],
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: command))
    expected = term.weight * term.func(env, **term.params)
    permuted = SonicRewards(
        reward.joint_names, [names[i] for i in math_order], reward.default_q,
        reward.kp, reward.kd, reward.action_scale, cfg=reward.cfg,
    )
    zero = torch.zeros(6, 29)
    actual = permuted(zero, zero, zero, bodies[:, math_order], reference[:, math_order], zero)[
        'tracking_vr_5point_local'
    ]
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    variables = (position, rotation, reference_position, reference_rotation)
    expected_grad = torch.autograd.grad(expected.sum(), variables, retain_graph=True)
    actual_grad = torch.autograd.grad(actual.sum(), variables)
    for actual_value, expected_value in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual_value, expected_value, rtol=3e-5, atol=2e-5)
        assert actual_value.abs().sum() > 0
    contract = reward.contract()
    assert contract['revision'] == 2
    assert contract['local_anchor'] == 'torso_Link'
    assert contract['point_bodies'] == term.params['body_names']
    assert contract['point_offsets'] == term.params['body_offsets']
    assert contract['weights']['tracking_vr_5point_local'] == term.weight == 2.0


def test_new_vr_uses_feet_without_changing_anti_shake_or_motor_terms():
    math, _, state, context, _ = gmt_fixture()
    reward = enable(math)
    legacy = SonicRewards(reward.joint_names, math.kinematics.body_names, reward.default_q,
                          reward.kp, reward.kd, reward.action_scale, cfg=SonicRewardsCfg())
    bodies = math.bodies(state).detach()
    q, dq, _, _ = math.layout.unpack(state)
    action = torch.randn_like(q) * .2
    changed = bodies.clone()
    changed[..., 10:13] = 0
    feet = [math.kinematics.body_names.index(name)
            for name in ('left_ankle_roll_Link', 'right_ankle_roll_Link')]
    changed[:, feet, 10] = 100.0
    current = reward(q, dq, action, changed, bodies, context[:, 1:30])
    old = legacy(q, dq, action, changed, bodies, context[:, 1:30])
    assert torch.equal(current['anti_shake_ang_vel'], torch.zeros(2))
    for name in ('anti_shake_ang_vel', 'motor_tn_serial', 'motor_tn_parallel'):
        torch.testing.assert_close(current[name], old[name], rtol=0, atol=0)
    torch.testing.assert_close(current['tracking_vr_5point_local'], torch.full((2,), 2.0))
    # A 10 cm foot error changes the four-point mean by .1^2 / 4.
    changed[:, feet[0], 0] += .1
    shifted = reward(q, dq, action, changed, bodies, context[:, 1:30])
    torch.testing.assert_close(shifted['tracking_vr_5point_local'], torch.full((2,), 2 * np.exp(-.25)))
    anti_ids = [math.kinematics.body_names.index(name)
                for name in ('torso_Link', 'left_wrist_yaw_Link', 'right_wrist_yaw_Link')]
    changed[:, anti_ids, 10] = torch.tensor([1.5, 2.5, 3.5])
    current = reward(q, dq, action, changed, bodies, context[:, 1:30])
    old = legacy(q, dq, action, changed, bodies, context[:, 1:30])
    for name in ('anti_shake_ang_vel', 'motor_tn_serial', 'motor_tn_parallel'):
        torch.testing.assert_close(current[name], old[name], rtol=0, atol=0)
    torch.testing.assert_close(current['anti_shake_ang_vel'], torch.full((2,), -.005 * 5 / 3))


def test_batch_time_dimensions_compilation_and_finite_gradients():
    math,_,state,context,_ = gmt_fixture()
    enable(math)
    states=state[None].repeat(2,1,1)
    contexts=context[None].repeat(2,1,1)
    action=torch.randn(2,2,29)*.1
    next_state=states.clone()
    next_q, next_dq, _, _ = math.layout.unpack(next_state)
    next_q += .01
    next_dq += .01
    args=[states,action,next_state,states,contexts]
    eager=[x.clone().requires_grad_(i in (1,2)) for i,x in enumerate(args)]
    compiled=[x.clone().requires_grad_(i in (1,2)) for i,x in enumerate(args)]
    expected=math.reward_terms(*eager)
    fn=torch.compile(math.reward_terms,backend='aot_eager',fullgraph=True)
    actual=fn(*compiled)
    assert set(actual)==set(math.reward_term_names)
    for key in expected:
        assert actual[key].shape==(2,2)
        torch.testing.assert_close(actual[key],expected[key])
    grad1=torch.autograd.grad(sum(v.sum() for v in expected.values()),[eager[1],eager[2]])
    grad2=torch.autograd.grad(sum(v.sum() for v in actual.values()),[compiled[1],compiled[2]])
    for a,b in zip(grad1,grad2):
        assert torch.isfinite(b).all() and b.abs().sum()>0
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-5)
    # Zero velocity and saturated T-N envelopes must both have finite gradients.
    for velocity in (0.,100.):
        q=torch.zeros(2,29,requires_grad=True)
        dq=torch.full((2,29),velocity,requires_grad=True)
        tau=torch.zeros(2,29,requires_grad=True)
        terms=math.sonic_rewards.motor_terms(q,dq,tau)
        grads=torch.autograd.grad(sum(t.sum() for t in terms),(q,dq,tau))
        assert all(torch.isfinite(v).all() for v in (*terms,*grads))
    torch._dynamo.reset()


def test_real_episode_and_full_clip_normalization_include_all_terms():
    math,_,state,context,_=gmt_fixture()
    enable(math)
    q,dq,root,_=math.layout.unpack(state)
    q[:]=math.default_q;dq.zero_();root[:,7:].zero_()
    terms=math.reward_terms(state,torch.zeros(2,29),state,state,context)
    assert math.max_step_reward==pytest.approx(.14)
    reward=sum(terms.values())
    torch.testing.assert_close(reward,torch.full((2,),.14))
    tracker=EpisodeStatistics(2,'cpu',max_step_reward=math.max_step_reward,reward_terms=math.reward_term_names)
    tracker.update(reward,torch.zeros(2,dtype=torch.bool),torch.ones(2,dtype=torch.bool),terms,
                   remaining_steps=torch.ones(2))
    metrics=tracker.metrics()
    assert metrics['episode_normalized_return']==pytest.approx(1.)
    for name in REWARD_WEIGHTS:
        assert f'episode_reward/{name}' in metrics
    clip=ClipResults([0],[2],['stand.npz'],math.dt,math.max_step_reward)
    clip.update(dict(motion=torch.tensor([0]),frame=torch.tensor([0]),reward=reward[:1],
                     terminated=torch.tensor([False]),truncated=torch.tensor([True])))
    assert clip.results[0]['normalized_return']==pytest.approx(1.)


def test_new_rewards_reach_actual_actor_critic_updates_and_resume_contract():
    algorithm,replay,bank=algorithm_fixture()
    enable(algorithm.math)
    algorithm.configure_kernels()
    metrics=algorithm.fit_world(replay,bank)
    metrics.update(algorithm.improve_policy(replay,bank))
    assert all(np.isfinite(value) for value in metrics.values())
    for key in REWARD_WEIGHTS:
        assert f'imagination_reward/{key}' in metrics
    assert metrics['actor_grad_norm']>0 and metrics['critic_grad_norm']>0
    contract=algorithm.math.sonic_rewards.contract()
    with pytest.raises(ValueError,match='reward_configuration'):
        validate_contract({'reward_configuration':contract},{})
    old = copy.deepcopy(contract)
    old['revision'] = 1
    old['weights']['tracking_vr_5point_local'] = 3.0
    with pytest.raises(ValueError, match='reward_configuration'):
        validate_contract({'reward_configuration': contract}, {'reward_configuration': old})
    saved=copy.deepcopy(algorithm.state_dict())
    algorithm.load_state_dict(saved)


def test_new_rewards_do_not_change_actor_state_or_full_split_onnx():
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint=Path(tmp)/'model.pt'
        payload,actor=passive_checkpoint_fixture(checkpoint)
        original_keys=set(actor.state_dict())
        enable(actor.math)
        assert set(actor.state_dict())==original_keys
        payload['contract']['reward_configuration']=actor.math.sonic_rewards.contract()
        payload['algorithm']['actor']=actor.state_dict()
        torch.save(payload,checkpoint)
        _,loaded,_=load_actor(checkpoint)
        assert set(loaded.state_dict())==original_keys
        manifest=export_checkpoint(checkpoint)
        assert set(manifest['models'])=={'full','encoder','decoder'}
        assert manifest['output_shape']==[1,29]


def test_task_scope_keeps_other_tasks_unchanged():
    from whole_body_tracking.tasks.supermimic.gmt_env_cfg import (
        A3UGmtSuperMimicEnvCfg,A3UGmtSuperMimicTerrainEnvCfg,A3UGmtSuperMimicFallRecoveryEnvCfg,
    )
    from whole_body_tracking.tasks.supermimic.env_cfg import A3USuperMimicEnvCfg
    current = A3UGmtSuperMimicEnvCfg()
    assert current.sonic_rewards
    assert current.mdp.sonic.vr_revision == 2
    assert current.mdp.sonic.tracking_vr_5point_local.weight == 2.0
    assert current.mdp.sonic.tracking_vr_5point_local.std == .1
    for cls in (A3USuperMimicEnvCfg,A3UGmtSuperMimicTerrainEnvCfg,A3UGmtSuperMimicFallRecoveryEnvCfg):
        cfg = cls()
        assert not getattr(cfg,'sonic_rewards',False)
        assert cfg.mdp.to_dict() == SuperMimicMdpCfg().to_dict()


def test_playback_restores_old_and_new_reward_sets_and_respects_override():
    cfg = SimpleNamespace(sonic_rewards=True)
    restore_reward_configuration(cfg, {})
    assert cfg.sonic_rewards is False
    restore_reward_configuration(cfg, {"reward_configuration": {"revision": 1}})
    assert cfg.sonic_rewards is True
    assert cfg.mdp.sonic.vr_revision == 1
    assert cfg.mdp.sonic.tracking_vr_5point_local.weight == 3.0
    restore_reward_configuration(cfg, {"reward_configuration": {"revision": 2}})
    assert cfg.sonic_rewards is True
    assert cfg.mdp.sonic.vr_revision == 2
    assert cfg.mdp.sonic.tracking_vr_5point_local.weight == 2.0
    cfg.sonic_rewards = False
    restore_reward_configuration(cfg, {"reward_configuration": {"revision": 1}}, ["env.sonic_rewards=false"])
    assert cfg.sonic_rewards is False
    with pytest.raises(ValueError, match="revision"):
        restore_reward_configuration(cfg, {"reward_configuration": {"revision": 99}})


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('metadata', ['absent', 'historical', 'complete'])
def test_checkpoint_playback_preserves_recorded_vr_layout_and_weights(legacy, metadata):
    math, _, state, context, _ = gmt_fixture()
    reward = enable(math, legacy=legacy)
    contract = {'reward_configuration': reward.contract()}
    if metadata != 'absent':
        contract['mdp_configuration'] = math.mdp_cfg.to_dict()
        if metadata == 'historical':
            contract['mdp_configuration']['sonic'].pop('vr_revision')
    cfg = SimpleNamespace(sonic_rewards=True, mdp=SuperMimicMdpCfg())
    restore_reward_configuration(cfg, contract)
    assert cfg.mdp.sonic == math.mdp_cfg.sonic
    restored = SonicRewards(reward.joint_names, math.kinematics.body_names, reward.default_q,
                            reward.kp, reward.kd, reward.action_scale, cfg=cfg.mdp.sonic)
    assert restored.contract() == reward.contract()
    bodies = math.bodies(state).detach()
    changed = bodies.clone()
    changed[:, math.kinematics.body_names.index('left_ankle_roll_Link'), 0] += .1
    q, dq, _, _ = math.layout.unpack(state)
    action = torch.zeros_like(q)
    expected = reward(q, dq, action, changed, bodies, context[:, 1:30])
    actual = restored(q, dq, action, changed, bodies, context[:, 1:30])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_return_sampler_uses_new_reward_ceiling_for_bootstrap():
    from whole_body_tracking.supermimic.learning.sampling import ReturnSampler
    from whole_body_tracking.tasks.supermimic.mdp import SuperMimicMotionCommand

    command = object.__new__(SuperMimicMotionCommand)
    command.cfg = SimpleNamespace(play_mode=False)
    command._env = SimpleNamespace(supermimic_math=SimpleNamespace(max_step_reward=.14))
    command.return_sampler = ReturnSampler(torch.tensor([4, 4]), 50.0)
    gamma = command.return_sampler.gamma
    command.return_lengths = torch.full((2,), 3)
    command.episode_return = torch.full((2,), .14 * 3)
    command.discounted_return = torch.full((2,), .14 * (1 + gamma + gamma**2))
    command.failed = torch.tensor([False, True])
    command.start_bin = torch.tensor([0, 1])
    command._flush_returns(torch.tensor([0, 1]))
    torch.testing.assert_close(command.return_sampler.returns, torch.tensor([.2, .2 * (1 - gamma**3)]))
