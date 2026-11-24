r"""用途：
Terrain reset alignment and pre-reset transition attribution without simulation.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_env.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_supermimic import fixture
from whole_body_tracking.supermimic.mdp.geometry import quat_exp
from whole_body_tracking.supermimic.mdp.terrain import TerrainMap
from whole_body_tracking.supermimic.mdp.terrain_reference import TerrainReferenceAdapter
from whole_body_tracking.tasks.supermimic import depth_env, mdp
from whole_body_tracking.tasks.supermimic.depth_env import DepthEnv
from whole_body_tracking.tasks.supermimic.terrain_command import TerrainMotionCommand
from whole_body_tracking.tasks.supermimic.terrain_env_cfg import A3USuperMimicTerrainEnvCfg


class Scene(dict):
    pass


def test_environment_resolves_camera_mount_before_scene_construction():
    cfg = SimpleNamespace(configure_depth_camera=Mock())

    def initialize(self, configuration, render_mode=None, **kwargs):
        cfg.configure_depth_camera.assert_called_once_with(resolve_mount=True)
        assert configuration is cfg
        assert render_mode == "rgb_array"
        assert kwargs == {"sentinel": 1}

    with patch.object(depth_env.SuperMimicEnv, "__init__", initialize):
        DepthEnv(cfg, render_mode="rgb_array", sentinel=1)


def command_fixture():
    math, _, bank, seed = fixture(2, length=40)
    bank.tensors["body_pos_w"][:, 0, 0] = torch.arange(40) * 0.1 + 10
    bank.tensors["body_pos_w"][:, 0, 1] = 3
    bank.tensors["body_quat_w"][:, 0] = quat_exp(torch.tensor([0.0, 0.0, torch.pi / 2]))
    bank.tensors["body_lin_vel_w"][:, 0, 0] = 1
    terrain_map = TerrainMap(torch.zeros(2, 21, 21), (-5, -5), 0.5)
    scene = Scene()
    scene.env_origins = torch.tensor([[100.0, 0, 0], [0, 100.0, 0]])
    scene.terrain = SimpleNamespace(
        terrain_origins=torch.zeros(1, 2, 3),
        terrain_levels=torch.zeros(2, dtype=torch.long),
        terrain_types=torch.arange(2),
        env_origins=scene.env_origins.clone(),
    )
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        scene=scene,
        supermimic_math=math,
        supermimic_terrain_map=terrain_map,
        episode_length_buf=torch.tensor([50, 50]),
    )
    command = object.__new__(TerrainMotionCommand)
    command._env = env
    command.cfg = A3USuperMimicTerrainEnvCfg().commands.motion
    command.cfg.play_mode = True
    command.reference_bank = bank
    command.reference_origin = torch.zeros(2, 7)
    command.reference_origin[:, 6] = 1
    command.reference_generation = torch.zeros(2, dtype=torch.long)
    command.terrain_adapter = TerrainReferenceAdapter(math, terrain_map)
    command._target_cache = torch.zeros(2, math.layout.state_dim)
    command._target_cache_frame = torch.full((2,), -1, dtype=torch.long)
    command._target_cache_motion = torch.full((2,), -1, dtype=torch.long)
    command._target_cache_valid = torch.zeros(2, dtype=torch.bool)
    command.motion_indices = torch.zeros(2, dtype=torch.long)
    command.time_steps = torch.tensor([5, 10])
    command._all_env_ids = torch.arange(2)
    command._env_origins = scene.env_origins
    command._cached_joint_pos = torch.zeros(2, 29)
    command._cached_joint_vel = torch.zeros(2, 29)
    command._cached_body_pos_w = torch.zeros(2, 14, 3)
    command._cached_body_quat_w = torch.zeros(2, 14, 4)
    command._cached_body_lin_vel_w = torch.zeros(2, 14, 3)
    command._cached_body_ang_vel_w = torch.zeros(2, 14, 3)
    command.terrain_target_metrics = {}
    command._terrain_episode_pending = torch.zeros(2, dtype=torch.bool)
    command._terrain_episode_failed = torch.zeros(2, dtype=torch.bool)
    command._terrain_episode_completed = torch.zeros(2, dtype=torch.bool)
    command._terrain_episode_progress = torch.zeros(2)
    command._terrain_episode_steps = torch.zeros(2, dtype=torch.long)
    command.robot = SimpleNamespace(
        data=SimpleNamespace(joint_pos_limits=torch.tensor([-2.0, 2.0]).expand(2, 29, 2)),
        write_joint_state_to_sim=Mock(),
        write_root_state_to_sim=Mock(),
    )
    return command, env, seed


def test_reset_writes_only_aligned_target_and_caches_repeated_single_frames():
    command, env, _ = command_fixture()
    original_compute = command._compute_target
    command._compute_target = Mock(side_effect=original_compute)
    command._resample_normal_command(torch.arange(2))
    assert command._compute_target.call_count == 1  # cache refresh reuses reset target
    torch.testing.assert_close(command.reference_origin[:, :2], torch.tensor([[10.5, 3], [11.0, 3]]))
    root = command.robot.write_root_state_to_sim.call_args.args[0]
    torch.testing.assert_close(root[:, :3], env.scene.env_origins + torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(root[:, 3:7], torch.tensor([[0.0, 0, 0, 1.0]]).expand(2, -1), atol=1e-6, rtol=0)
    torch.testing.assert_close(root[:, 7:10], torch.tensor([[0.0, -1.0, 0.0]]).expand(2, -1), atol=1e-6, rtol=0)
    assert command.robot.write_root_state_to_sim.call_count == 1
    first, valid = command.target_reference(command.motion_indices, command.time_steps + 1, 1)
    again, _ = command.target_reference(command.motion_indices, command.time_steps + 1, 1)
    assert command._compute_target.call_count == 2
    torch.testing.assert_close(first, again)
    assert valid.all()
    command._resample_normal_command(torch.arange(2))
    assert command._compute_target.call_count == 3  # reset invalidates despite same clip/frame


def test_reset_uses_actual_terrain_height_before_the_only_simulator_write():
    command, env, _ = command_fixture()
    env.supermimic_terrain_map.heights[0] = 0.1
    env.supermimic_terrain_map.heights[1] = 0.2
    command._resample_normal_command(torch.arange(2))
    root = command.robot.write_root_state_to_sim.call_args.args[0]
    torch.testing.assert_close(root[:, 2], torch.tensor([1.1, 1.2]), atol=1e-6, rtol=0)
    assert command.robot.write_root_state_to_sim.call_count == 1


def test_curriculum_uses_captured_episode_and_changes_origins_before_resampling():
    command, env, seed = command_fixture()
    command.cfg.play_mode = False
    state = seed["state"].clone()
    root = command.reference_bank.layout.unpack(state)[2]
    root[:, 0] = 1.2
    command.record_terrain_episode(state, {}, torch.tensor([False, True]), torch.tensor([True, False]))
    env.episode_length_buf.zero_()  # automatic manager reset must not erase captured evidence

    def update(ids, up, down):
        assert up.tolist() == [True, False]
        assert down.tolist() == [False, True]
        env.scene.terrain.env_origins[ids, 0] += 12

    env.scene.terrain.update_env_origins = Mock(side_effect=update)

    def resample(ids):
        torch.testing.assert_close(command._env_origins[:, 0], torch.tensor([112.0, 12.0]))

    with patch.object(mdp.SuperMimicMotionCommand, "_resample_command", side_effect=resample) as parent:
        command._resample_command(torch.arange(2))
        parent.assert_called_once()
    assert not command._terrain_episode_pending.any()


def test_depth_environment_preserves_old_tile_and_reference_origin_across_autoreset():
    math, _, _, seed = fixture()
    env = SimpleNamespace()
    origin = torch.tensor([[10.0, 0, 1.0, 0, 0, 0, 1], [20.0, 0, 1.0, 0, 0, 0, 1]])
    command = SimpleNamespace(
        fresh_reset=torch.ones(2, dtype=torch.bool),
        motion_indices=torch.tensor([0, 1]),
        time_steps=torch.tensor([50, 70]),
        reference_origin=origin.clone(),
    )
    env.command_manager = SimpleNamespace(get_term=lambda _: command)
    scene = Scene()
    scene.terrain = SimpleNamespace(
        terrain_levels=torch.tensor([0, 1]),
        terrain_types=torch.tensor([0, 1]),
        terrain_origins=torch.zeros(2, 2, 3),
    )
    env.scene = scene

    def base_step(self, action):
        self.supermimic_transition.update(
            next_state=seed["state"], terminated=torch.tensor([True, False]), truncated=torch.zeros(2, dtype=torch.bool)
        )
        scene.terrain.terrain_levels[:] = 0
        command.reference_origin.zero_()
        command.time_steps.zero_()
        self.supermimic_termination_reasons = {}
        # Slot 1 is an external GUI reset after capture, not a physical failure.
        return {}, torch.zeros(2), torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {}

    with (
        patch.object(depth_env.mdp, "state_observation", return_value=seed["state"]),
        patch.object(depth_env.mdp, "sim_context", return_value=seed["context"]),
        patch.object(depth_env.ManagerBasedRLEnv, "step", base_step),
    ):
        DepthEnv.step(env, torch.zeros(2, 29))
    assert env.supermimic_terrain_transition["terrain_id"].tolist() == [0, 3]
    torch.testing.assert_close(env.supermimic_terrain_transition["reference_origin"], origin)
    assert env.supermimic_transition["frame"].tolist() == [50, 70]
    assert env.supermimic_transition["terminated"].tolist() == [True, False]
    assert env.supermimic_transition["truncated"].tolist() == [False, True]


def test_fallen_uses_terrain_adapted_root_height():
    math, _, _, seed = fixture()
    next_state = seed["state"].clone()
    math.layout.unpack(next_state)[2][:, 2] += 0.4  # correct root on a raised stair platform
    command = SimpleNamespace(
        motion_indices=torch.zeros(2, dtype=torch.long),
        time_steps=torch.zeros(2, dtype=torch.long),
        target_reference=Mock(return_value=(next_state[:, None], torch.ones(2, 1, dtype=torch.bool))),
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: command))
    assert math.terminated(next_state, seed["state"]).all()  # old flat callback would mark a fall
    with (
        patch.object(depth_env.mdp, "state_observation", return_value=next_state),
        patch.object(depth_env.mdp, "tracking_math", return_value=math),
    ):
        assert not depth_env.fallen(env).any()


def test_task_uses_terrain_callbacks_and_existing_walking_reference():
    from pathlib import Path
    from isaaclab.utils.string import string_to_callable

    cfg = A3USuperMimicTerrainEnvCfg()
    assert cfg.commands.motion.class_type is TerrainMotionCommand
    assert Path(cfg.commands.motion.motion_file).is_file()
    assert Path(cfg.commands.motion.motion_file).name.startswith("walk")
    assert string_to_callable(str(cfg.rewards.tracking.func)) is depth_env.capture_reward
    assert string_to_callable(str(cfg.terminations.fallen.func)) is depth_env.fallen
    assert string_to_callable(str(cfg.terminations.out_of_terrain.func)) is depth_env.out_of_terrain
    assert cfg.terminations.out_of_terrain.time_out is True
