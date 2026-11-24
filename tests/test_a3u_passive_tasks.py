r"""用途：
All A3U tasks keep active policy interfaces while simulating passive feet.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_a3u_passive_tasks.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    gmt：是否使用 GMT 协议，与原协议作对照。由 pytest 自动枚举，不是 CLI 参数。
    task：待验证的平地/深度/GMT 深度任务 ID。由 pytest 自动枚举，不是 CLI 参数。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
"""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import gymnasium as gym
import pytest
import torch

import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.robots.a3u import JOINT_ORDER
from whole_body_tracking.robots.a3u_passive import PASSIVE_BODY_NAMES, SIM_BODY_ORDER, SIM_JOINT_ORDER
from whole_body_tracking.supermimic.mdp.depth_camera import DepthCameraCfg, LocalMapCfg
from whole_body_tracking.supermimic.depth_exporter import export_depth_checkpoint, load_depth_actor
from whole_body_tracking.supermimic.learning.depth_models import DepthMapRefiner
from whole_body_tracking.supermimic.exporter import export_checkpoint, load_actor
from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.learning.models import Critic, MotionPolicy, WorldModel
from whole_body_tracking.supermimic.mdp.passive_kinematics import MJCF, PassiveA3UKinematics
from whole_body_tracking.supermimic.protocol import DEPTH_TASK, FLAT_TASK, GMT_DEPTH_TASK, policy_types
from whole_body_tracking.supermimic.mdp.state import PassiveStateLayout, TrackingMath
from whole_body_tracking.supermimic.mdp.terrain import TerrainMap
from whole_body_tracking.supermimic.mdp.terrain_reference import TerrainReferenceAdapter
from whole_body_tracking.tasks.supermimic import mdp
from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import UNDESIRED_CONTACT_EXPR
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.observations import proprioception_observations
from whole_body_tracking.tasks.tracking.presets import TrackingPhysicsCfg, validate_a3u_physics
from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets


def passive_math(gmt=False):
    fk = PassiveA3UKinematics()
    layout = GmtStateLayout(33, 14, mass_bodies=34) if gmt else PassiveStateLayout()
    midpoint, half = (fk.q_lo + fk.q_hi) / 2, (fk.q_hi - fk.q_lo) / 2
    cls = GmtTrackingMath if gmt else TrackingMath
    return cls(layout, torch.zeros(33), midpoint - .9 * half, midpoint + .9 * half, kinematics=fk)


def states(math, count=2):
    root = torch.zeros(count, 13)
    root[:, 2], root[:, 6] = 1., 1.
    state = math.layout.pack(torch.zeros(count, 29), torch.zeros(count, 29), root, torch.zeros(count, 29))
    context = torch.zeros(count, math.layout.context_dim)
    context[:, 0] = .75
    return state, context


def test_every_registered_a3u_task_has_the_same_native_foot_contract():
    tasks = [name for name in gym.registry if "A3U" in name]
    assert len(tasks) == 7
    for task in tasks:
        for override in ([], ["physics=newton_mjwarp"]):
            cfg, _ = resolve_env_cfg_with_presets(task, override, agent_cfg_entry_point=None)
            validate_a3u_physics(cfg)
            assert cfg.passive_foot
            assert cfg.scene.robot.joint_ordering == SIM_JOINT_ORDER
            assert cfg.scene.robot.body_ordering == SIM_BODY_ORDER
            assert len(cfg.scene.robot.body_ordering) == 34
            assert cfg.scene.robot.spawn.variants == {"Physics": "mujoco"}
            assert cfg.actions.joint_pos.joint_names == JOINT_ORDER
            assert cfg.actions.joint_pos.preserve_order
            assert tuple(cfg.commands.motion.reference_joint_names) == tuple(JOINT_ORDER)
            assert (cfg.sim.dt, cfg.decimation) == (.001, 20)
            assert getattr(cfg, "fall_recovery", False) == ("fall-recovery" in task)
            if "Terrain" in task:
                cfg.configure_depth_camera(resolve_mount=True)
                assert cfg.scene.depth_camera.prim_path.endswith("/torso_Link")
    # G1 and other humanoids continue using the original preset.
    assert not TrackingPhysicsCfg().newton_mjwarp.solver_cfg.use_mujoco_contacts


def test_sonic_reference_reset_clears_passive_velocity_and_keeps_29_joint_metrics():
    cfg, _ = resolve_env_cfg_with_presets("Tracking-Flat-A3U-Sonic-v0", agent_cfg_entry_point=None)
    command = object.__new__(MotionCommand)
    command.cfg = cfg.commands.motion
    command.cfg.spawn_ground_clearance = 0
    command.cfg.joint_position_range = (0, 0)
    command.cfg.pose_range = command.cfg.velocity_range = {}
    command._env = SimpleNamespace(device="cpu", num_envs=2)
    command.reference_joint_ids = list(range(29))
    command._refresh_motion_cache = Mock()
    command._cached_joint_pos = torch.full((2, 29), .1)
    command._cached_joint_vel = torch.full((2, 29), .2)
    command._cached_body_pos_w = torch.zeros(2, 14, 3)
    command._cached_body_pos_w[..., 2] = 1.
    command._cached_body_quat_w = torch.zeros(2, 14, 4)
    command._cached_body_quat_w[..., 3] = 1.
    command._cached_body_lin_vel_w = torch.zeros(2, 14, 3)
    command._cached_body_ang_vel_w = torch.zeros(2, 14, 3)
    command._env_origins = torch.zeros(2, 3)
    wrap = lambda x: SimpleNamespace(torch=x)
    command.robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=wrap(torch.ones(2, 33)), joint_vel=wrap(torch.ones(2, 33)),
            default_joint_pos=wrap(torch.zeros(2, 33)),
            soft_joint_pos_limits=wrap(torch.tensor([-1., 1.]).expand(2, 33, 2)),
        ), write_joint_state_to_sim=Mock(), write_root_state_to_sim=Mock(),
    )
    command._resample_normal_command(torch.tensor([1]))
    q, dq = command.robot.write_joint_state_to_sim.call_args.args
    assert q.shape == dq.shape == (1, 33)
    torch.testing.assert_close(q[:, :29], torch.full((1, 29), .1))
    torch.testing.assert_close(dq[:, :29], torch.full((1, 29), .2))
    assert not q[:, 29:].any() and not dq[:, 29:].any()
    assert command.robot_joint_pos.shape == command.robot_joint_vel.shape == (2, 29)
    import re
    assert all(re.match(UNDESIRED_CONTACT_EXPR, name) is None for name in PASSIVE_BODY_NAMES)


def test_sonic_proprioception_ignores_passive_joint_sensors():
    from isaaclab.managers import SceneEntityCfg

    wrap = lambda x: SimpleNamespace(torch=x)
    data = SimpleNamespace(joint_pos=wrap(torch.zeros(2, 33)), joint_vel=wrap(torch.zeros(2, 33)),
                           projected_gravity_b=wrap(torch.tensor([[0., 0., -1.]]).expand(2, -1)),
                           root_ang_vel_b=wrap(torch.zeros(2, 3)))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, num_envs=2, device="cpu",
                          common_step_counter=0, episode_length_buf=torch.ones(2),
                          action_manager=SimpleNamespace(action=torch.zeros(2, 29)))
    selected = SceneEntityCfg("robot", joint_ids=list(range(29)))
    first = proprioception_observations(env, apply_noise=False, asset_cfg=selected, history_key="before")
    data.joint_pos.torch[:, 29:] = 123
    data.joint_vel.torch[:, 29:] = 456
    second = proprioception_observations(env, apply_noise=False, asset_cfg=selected, history_key="after")
    assert first.shape == (2, 930)
    torch.testing.assert_close(first, second)


@pytest.mark.parametrize("gmt", [False, True])
def test_passive_state_is_privileged_and_world_model_learns_all_33_joints(gmt):
    math = passive_math(gmt)
    state, context = states(math)
    reference = state.clone()
    changed = state.clone()
    q, dq, _, _ = math.layout.unpack(changed)
    q[:, 29:], dq[:, 29:] = .03, .4
    torch.testing.assert_close(math.observation(state, context, reference), math.observation(changed, context, reference))
    assert not torch.equal(math.features(state), math.features(changed))
    task = GMT_DEPTH_TASK if gmt else FLAT_TASK
    cfg_type = policy_types(task)[0]
    cfg = cfg_type(world_hidden=(16,), encoder_hidden=(16,), decoder_hidden=(16,), critic_hidden=(16,),
                   compile_kernels=False, amp_dtype="none")
    world = WorldModel(math, cfg)
    action = torch.randn(2, 29) * .1
    world.observe(state, action, context, changed, valid=torch.ones(2, dtype=torch.bool))
    optimizer = torch.optim.Adam(world.parameters(), lr=1e-3)
    loss = (world(state, action, context)[:, :79] - changed[:, :79]).square().mean()
    optimizer.zero_grad()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in world.parameters() if p.grad is not None)
    optimizer.step()
    assert world.output_norm.mean.numel() == 78
    assert math.layout.state_dim == 108
    if not gmt:
        actor, critic = MotionPolicy(math, cfg), Critic(math, cfg)
        refs = state[:, None].repeat(1, 11, 1)
        goal = math.goal(refs[:, 0], refs[:, 1:])
        obs = math.observation(state, context, state)
        assert obs.shape == (2, 99) and goal.shape == (2, 730)
        assert actor(obs[:, None].expand(-1, 10, -1), goal).shape == (2, 29)
        assert critic(math.critic_features(state, state, goal, context)).shape == (2,)


def test_terrain_ik_uses_new_rear_forefoot_toe_geometry_and_leaves_passive_targets_relaxed():
    math = passive_math(True)
    state, _ = states(math)
    terrain = TerrainMap(torch.full((2, 21, 21), .1), (-5, -5), .5)
    adapter = TerrainReferenceAdapter(math, terrain, iterations=2)
    assert adapter.mjcf == MJCF
    assert adapter.sphere_centers.shape[1] > 13
    assert adapter.sphere_centers[..., 0].amax() > .17  # toe beyond forefoot pivot
    refs = state[:, None].repeat(1, 11, 1)
    result = adapter.adapt(refs, torch.arange(2), trim=4)
    assert result.shape == (2, 3, 108)
    q, dq, _, _ = math.layout.unpack(result)
    assert not q[..., 29:].any() and not dq[..., 29:].any()
    assert torch.isfinite(adapter.foot_surface(result)).all()


@pytest.mark.parametrize("task", [FLAT_TASK, DEPTH_TASK, GMT_DEPTH_TASK])
def test_new_passive_policy_exports_keep_existing_full_and_split_protocols(tmp_path, task):
    depth = "Terrain" in task
    math = passive_math(task == GMT_DEPTH_TASK)
    cfg_type, _, _, actor_type = policy_types(task)
    cfg = cfg_type(world_hidden=(16,), encoder_hidden=(16,), decoder_hidden=(16,), critic_hidden=(16,),
                   compile_kernels=False, amp_dtype="none")
    map_cfg = LocalMapCfg()
    actor = actor_type(math, cfg, 2 * map_cfg.ny * map_cfg.nx) if depth else actor_type(math, cfg)
    contract = dict(task=task, asset_hash=math.kinematics.asset_hash, joint_names=JOINT_ORDER,
                    sim_joint_names=SIM_JOINT_ORDER, passive_foot=True, fall_recovery=False,
                    tracked_body_names=list(math.kinematics.body_names), step_dt=.02,
                    reward_body_velocity="link_origin", action_scale=[.25]*29)
    algorithm = {"actor": actor.state_dict()}
    if depth:
        contract["perception"] = dict(camera=asdict(DepthCameraCfg()), map=asdict(map_cfg),
            kind="projected_depth_height_map", height_convention="ground_z-minus-map_origin_z",
            map_channels=["height", "known"], map_memory="latest camera frame; no simulator-pose fusion")
        algorithm["perception"] = DepthMapRefiner(cfg.perception_width, cfg.perception_max_residual).state_dict()
    checkpoint = tmp_path / "model_1.pt"
    torch.save(dict(format_version=2, iteration=1, config=cfg.to_dict(), contract=contract, algorithm=algorithm), checkpoint)
    if depth:
        _, restored, _, restored_math = load_depth_actor(checkpoint)
        manifest = export_depth_checkpoint(checkpoint)
    else:
        _, restored, restored_math = load_actor(checkpoint)
        manifest = export_checkpoint(checkpoint)
    assert restored_math.layout.state_dim == 108
    assert restored.obs_norm.mean.numel() == (93 if task == GMT_DEPTH_TASK else 99)
    assert restored.goal_norm.mean.numel() == (640 if task == GMT_DEPTH_TASK else 730)
    assert len(manifest["default_q"]) == len(manifest["contract"]["joint_names"]) == 29
    assert manifest["models"]["decoder"]["output_shape"] == [1, 29]
    assert manifest["output_shape"] == [1, 29]
    assert manifest["split_max_abs_error"] < 2e-5


def test_legacy_calibration_never_offsets_passive_spring_rest_position():
    math = passive_math()
    state, context = states(math)
    default = torch.zeros(2, 33)
    action = SimpleNamespace(_offset=torch.zeros(2, 29))
    env = SimpleNamespace(supermimic_math=math, supermimic_context=context, device="cpu",
                          cfg=SimpleNamespace(passive_foot=True),
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(default_joint_pos=default))},
                          action_manager=SimpleNamespace(get_term=lambda name: action))
    mdp.reset_calibration(env, torch.arange(2))
    torch.testing.assert_close(default[:, :29], action._offset)
    torch.testing.assert_close(context[:, 1:30], action._offset)
    assert not default[:, 29:].any()


@pytest.mark.parametrize("gmt", [False, True])
def test_passive_depth_updates_world_actor_critic_and_perception(gmt):
    from test_supermimic_depth_algorithm import fixture
    from whole_body_tracking.supermimic.learning.depth_algorithm import DepthSuperMimic
    from whole_body_tracking.supermimic.learning.gmt_algorithm import GmtDepthSuperMimic
    from whole_body_tracking.supermimic.learning.gmt_replay import GmtReplayBuffer
    from whole_body_tracking.supermimic.mdp.reference import ReferenceBank
    from whole_body_tracking.supermimic.learning.replay import ReplayBuffer

    torch.manual_seed(41)
    original, old_replay, old_bank = fixture()
    math = passive_math(gmt)
    bank = ReferenceBank(old_bank.tensors, old_bank.offsets, old_bank.lengths, math.layout,
                         kinematics=math.kinematics, velocity_modes=old_bank.velocity_modes)
    cfg_type = policy_types(GMT_DEPTH_TASK if gmt else DEPTH_TASK)[0]
    cfg = cfg_type(**{**original.cfg.to_dict(), "history_length": 10, "future_frames": 10,
                     "latent_dim": 40 if gmt else original.cfg.latent_dim})
    algorithm_type = GmtDepthSuperMimic if gmt else DepthSuperMimic
    algorithm = algorithm_type(math, cfg, original.terrain)
    extras = (*old_replay.extra_fields, "physics_valid")
    replay = (GmtReplayBuffer(32, 2, extra_fields=extras, layout=math.layout) if gmt
              else ReplayBuffer(32, 2, extra_fields=extras))
    for step in range(24):
        row = {key: value[step].clone() for key, value in old_replay.data.items() if key != "episode"}
        for key in ("state", "next_state"):
            row[key] = math.layout.pack(*original.math.layout.unpack(row[key]))
        context = torch.zeros(2, math.layout.context_dim)
        context[:, :33] = row["context"]
        row.update(context=context, physics_valid=torch.ones(2, dtype=torch.bool))
        if gmt:
            row.update(push=torch.zeros(2, 6), push_countdown=torch.full((2,), 200 - step))
        algorithm.observe_transition(row)
        replay.append(**row)
    learners = ("world", "actor", "critic", "perception")
    before = {name: [p.detach().clone() for p in getattr(algorithm, name).parameters()] for name in learners}
    metrics = algorithm.fit_world(replay, bank)
    metrics.update(algorithm.improve_policy(replay, bank))
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values()), metrics
    for name in learners:
        params = list(getattr(algorithm, name).parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before[name], params, strict=True)), name
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params), name
