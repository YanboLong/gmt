r"""用途：
Terrain geometry, differentiable queries, and camera capture timing on CPU.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_terrain.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
"""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from whole_body_tracking.supermimic.mdp.depth_camera import DepthCameraCfg, LocalMapCfg, camera_pose
from whole_body_tracking.supermimic.mdp.geometry import quat_exp
from whole_body_tracking.supermimic.mdp.terrain import (
    TerrainMap,
    fuse_observed_maps,
    stepped_tile_mesh,
    terrain_ids,
    terrain_level_changes,
)


def test_bilinear_queries_use_correct_tile_and_differentiable_positions():
    y, x = torch.meshgrid(torch.arange(5.0), torch.arange(5.0), indexing="ij")
    maps = TerrainMap(torch.stack((x + 2 * y, 3 + x + 2 * y)), (0, 0), 1.0)
    xy = torch.tensor([[[1.2, 2.3], [2.4, 1.5]], [[1.2, 2.3], [-0.1, 0.0]]], requires_grad=True)
    values, valid = maps.sample_with_validity(xy, torch.tensor([0, 1]))
    torch.testing.assert_close(values, torch.tensor([[5.8, 5.4], [8.8, 3.0]]))
    assert valid.tolist() == [[True, True], [True, False]]
    values[0].sum().backward()
    torch.testing.assert_close(xy.grad[0], torch.tensor([[1.0, 2.0], [1.0, 2.0]]))


def test_scan_queries_new_imagined_position_and_yaw():
    y, x = torch.meshgrid(torch.arange(101) * 0.1 - 5, torch.arange(101) * 0.1 - 5, indexing="ij")
    maps = TerrainMap((x + 2 * y).unsqueeze(0), (-5, -5), 0.1)
    root = torch.zeros(2, 13)
    root[:, 2] = 1.0
    root[:, 6] = 1.0
    root[1, 3:7] = quat_exp(torch.tensor([0.0, 0.0, torch.pi / 2]))
    output = maps.scan(root, torch.zeros(2, dtype=torch.long))
    assert output.shape == (2, 2, 15, 21)
    torch.testing.assert_close(output[:, 0, 7, 5], torch.ones(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(output[:, 0, 7, 15], torch.tensor([0.0, -1.0]), atol=1e-6, rtol=0)
    root[:, 0] += 0.2
    changed = maps.scan(root, torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(changed[:, 0], output[:, 0] - 0.2, atol=2e-6, rtol=0)


def test_shared_boundary_uses_margin_and_per_tile_coordinates_for_rollout_batches():
    maps = TerrainMap(torch.zeros(2, 25, 25), torch.tensor([[-6.0, -6.0], [0.0, 0.0]]), 0.5)
    xy = torch.tensor([[[5.49, 0.0], [0.51, 6.0]], [[5.5, 0.0], [0.5, 6.0]]])
    ids = torch.tensor([[0, 1]])
    assert maps.outside_bounds(xy, ids).tolist() == [[False, False], [True, True]]
    # Physical and imagined reference checks use the same boundary even when
    # the root itself still lies within both the tile and the safety margin.
    assert maps.sample_with_validity(xy, ids)[1].all()
    assert not maps.outside_bounds(xy[0], ids[0]).any()
    assert maps.outside_bounds(xy[1], ids[0]).all()
    with pytest.raises(ValueError, match="positive interior"):
        maps.outside_bounds(xy, ids, margin=6.0)


def test_tile_geometry_central_platform_and_private_rng():
    np.random.seed(37)
    state = np.random.get_state()
    for kind in ("flat", "random_steps", "stairs", "inverted_pyramid"):
        mesh, origin = stepped_tile_mesh(kind, size=(4.0, 4.0), platform_width=1.0, seed=123)
        assert mesh.is_winding_consistent
        np.testing.assert_allclose(origin, [2, 2, 0])
        top = mesh.face_normals[:, 2] > 0.99
        centroids = mesh.triangles_center[top]
        central = (abs(centroids[:, 0] - 2) < 0.5) & (abs(centroids[:, 1] - 2) < 0.5)
        np.testing.assert_allclose(centroids[central, 2], 0)
        if kind != "flat":
            assert mesh.vertices[:, 2].max() > 0
    after = np.random.get_state()
    np.testing.assert_equal(state[1], after[1])
    assert state[2:] == after[2:]


def test_scene_raster_uses_actual_mesh_and_spawn_height():
    mesh, origin = stepped_tile_mesh("inverted_pyramid", size=(4, 4), platform_width=1.0, step_height=0.08)
    mesh.apply_translation([-2, -2, 0.3])
    scene = SimpleNamespace(
        supermimic_mesh=mesh,
        device="cpu",
        terrain_origins=torch.tensor([[[0.0, 0.0, 0.3]]]),
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(size=(4, 4))),
    )
    maps = TerrainMap.from_scene(scene, resolution=0.1)
    values = maps.sample(torch.tensor([[0.0, 0.0], [0.75, 0.0], [1.25, 0.0]]), torch.tensor(0))
    torch.testing.assert_close(values, torch.tensor([0.0, 0.08, 0.16]), atol=1e-6, rtol=0)
    torch.testing.assert_close(maps.origins, torch.tensor([[0.0, 0.0, 0.3]]))


def test_terrain_ids_follow_shared_tile_layout():
    terrain = SimpleNamespace(
        terrain_origins=torch.zeros(4, 4, 3),
        terrain_levels=torch.tensor([0, 2, 3]),
        terrain_types=torch.tensor([1, 3, 0]),
    )
    assert terrain_ids(terrain).tolist() == [1, 11, 12]


def test_curriculum_promotes_only_progressed_successful_episodes():
    up, down = terrain_level_changes(
        torch.tensor([False, False, True, False, False]),
        torch.tensor([True, True, True, True, False]),
        torch.tensor([1.0, 0.1, 2.0, 1.0, 1.0]),
        torch.tensor([100, 100, 100, 2, 100]),
    )
    assert up.tolist() == [True, False, False, False, False]
    assert down.tolist() == [False, False, True, False, False]


def test_optional_map_reprojection_only_keeps_observed_unexpired_cells():
    config = LocalMapCfg()
    old = torch.zeros(1, 2, config.ny, config.nx)
    old[0, :, 7, 5] = torch.tensor([-1.0, 1.0])
    pose = torch.tensor([[0.0, 0.0, 1.0, 0, 0, 0, 1]])
    new_pose = pose.clone()
    new_pose[0, :3] += torch.tensor([0.1, 0, 0.2])
    measured = torch.zeros_like(old)
    age = torch.zeros(1, config.ny, config.nx)
    result, ages = fuse_observed_maps(old, pose, age, measured, new_pose, torch.tensor([0.1]), 1.0, config)
    assert result[:, 1].sum() == 1
    torch.testing.assert_close(result[0, :, 7, 4], torch.tensor([-1.2, 1.0]))
    torch.testing.assert_close(ages[0, 7, 4], torch.tensor(0.1))
    expired, _ = fuse_observed_maps(old, pose, age, measured, new_pose, torch.tensor([1.1]), 1.0, config)
    assert expired[:, 1].sum() == 0


def test_camera_map_and_capture_anchor_stay_fixed_between_camera_frames():
    from whole_body_tracking.tasks.supermimic.terrain_mdp import (
        camera_geometry_metrics,
        camera_map_pose,
        depth_observation,
    )

    camera_cfg = DepthCameraCfg()
    root = torch.tensor([[0.0, 0.0, 1.0, 0, 0, 0, 1]])
    optical_pos, optical_quat = camera_pose(root[:, :3], root[:, 3:7], camera_cfg)
    camera = SimpleNamespace(
        frame=torch.tensor([1]),
        data=SimpleNamespace(
            output={"distance_to_image_plane": torch.full((1, camera_cfg.height, camera_cfg.width, 1), 0.8)},
            pos_w=optical_pos,
            quat_w_ros=optical_quat,
        ),
    )

    class Scene(dict):
        env_origins = torch.zeros(1, 3)

    env = SimpleNamespace(
        num_envs=1,
        common_step_counter=0,
        episode_length_buf=torch.tensor([1]),
        scene=Scene(
            depth_camera=camera,
            robot=SimpleNamespace(
                body_names=[camera_cfg.parent_body],
                data=SimpleNamespace(root_link_pose_w=root, body_link_pose_w=root[:, None]),
            ),
        ),
        cfg=SimpleNamespace(
            depth_map_history_seconds=0.0,
            depth_camera_profile=asdict(camera_cfg),
            commands=SimpleNamespace(motion=SimpleNamespace(play_mode=True)),
        ),
    )
    first = depth_observation(env).clone()
    first_pose = camera_map_pose(env).clone()
    assert first[:, 1].sum() > 0
    metrics = camera_geometry_metrics(env)
    assert metrics["camera_geometry_samples"] == 1
    assert metrics["camera_position_error_max_m"] < 1e-6
    assert metrics["camera_orientation_error_max_rad"] < 1e-6
    assert camera_geometry_metrics(env) == {}
    env.common_step_counter += 1
    root[:, 0] += 0.1
    torch.testing.assert_close(depth_observation(env), first)
    torch.testing.assert_close(camera_map_pose(env), first_pose)
    assert camera_geometry_metrics(env) == {}  # moving torso does not invalidate stale-frame comparison
    camera.frame += 1
    camera.data.pos_w[:, 0] += 0.1
    torch.testing.assert_close(camera_map_pose(env)[:, 0], torch.tensor([0.1]))
    assert camera_geometry_metrics(env)["camera_position_error_max_m"] < 1e-6
    # A manual reset can reuse frame=1 and common_step_counter. Generation
    # changes still invalidate the capture anchor and prevent an old-image leak.
    env.command_manager = SimpleNamespace(get_term=lambda _: SimpleNamespace(reference_generation=torch.tensor([1])))
    env.episode_length_buf.zero_()
    root[:, 0] += 0.4
    camera.data.pos_w[:, 0] += 0.4
    torch.testing.assert_close(camera_map_pose(env)[:, 0], torch.tensor([0.5]))
    assert camera_geometry_metrics(env)["camera_position_error_max_m"] < 1e-6
    camera.frame += 1
    camera.data.pos_w[:, 1] += 0.02
    camera_map_pose(env)
    assert camera_geometry_metrics(env)["camera_position_error_max_m"] == pytest.approx(0.02)
    env.cfg.depth_map_history_seconds = 1.0
    with pytest.raises(ValueError, match="deployable odometry"):
        depth_observation(env)


def test_scene_has_four_tile_types_and_real_d415_sensor_mount():
    from whole_body_tracking.tasks.supermimic.terrain_env_cfg import A3USuperMimicTerrainEnvCfg

    with patch(
        "whole_body_tracking.tasks.supermimic.terrain_env_cfg._body_path_in_usd",
        side_effect=AssertionError("Pre-launch config must not open USD"),
    ):
        cfg = A3USuperMimicTerrainEnvCfg()
        cfg.configure_depth_camera()
    assert cfg.scene.depth_camera.prim_path == "{ENV_REGEX_NS}/Robot/.*/torso_Link"
    cfg.configure_depth_camera(resolve_mount=True)
    assert len(cfg.scene.terrain.terrain_generator.sub_terrains) == 4
    assert not any(sub.convert_to_heightfield for sub in cfg.scene.terrain.terrain_generator.sub_terrains.values())
    camera = cfg.scene.depth_camera
    assert camera.prim_path.endswith("/torso_Link")
    assert "/Geometry/pelvis_link/waist_yaw_Link/waist_roll_Link/torso_Link" in camera.prim_path
    assert camera.offset.convention == "ros"
    assert camera.update_period == 0.1
    np.testing.assert_allclose(camera.offset.pos, [0.124480946106383, 0, -0.0322504622882431])
    assert cfg.depth_map_history_seconds == 0
    cfg.depth_camera_profile["mount_position"] = (0.15, 0.01, -0.04)
    cfg.depth_camera_update_period = 0.02
    cfg.configure_depth_camera()
    np.testing.assert_allclose(cfg.scene.depth_camera.offset.pos, [0.15, 0.01, -0.04])
    assert cfg.scene.depth_camera.update_period == 0.02


def test_camera_runtime_mount_resolves_custom_usd_hierarchy(tmp_path):
    from whole_body_tracking.tasks.supermimic.terrain_env_cfg import A3USuperMimicTerrainEnvCfg

    usd = tmp_path / "custom.usda"
    usd.write_text(
        '#usda 1.0\n(defaultPrim = "Robot")\n'
        'def Xform "Robot" {\n def Xform "custom_group" {\n'
        '  def Xform "custom_torso" (prepend apiSchemas = ["PhysicsRigidBodyAPI"]) {}\n }\n}\n'
    )
    cfg = A3USuperMimicTerrainEnvCfg()
    cfg.scene.robot.spawn.usd_path = str(usd)
    cfg.depth_camera_profile["parent_body"] = "custom_torso"
    cfg.configure_depth_camera(resolve_mount=True)
    assert cfg.scene.depth_camera.prim_path == "{ENV_REGEX_NS}/Robot/custom_group/custom_torso"
