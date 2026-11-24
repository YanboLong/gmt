r"""用途：
Physical camera conventions and observed-only local-map projection.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_camera.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import math
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace

import torch

from whole_body_tracking.assets import A3U_SENSOR_URDF
from whole_body_tracking.supermimic.mdp.depth_camera import (
    DepthCameraCfg,
    LocalMapCfg,
    camera_pose,
    deproject_depth,
    optical_rays,
    points_to_height_map,
    project_depth_to_map,
    ray_distance_to_z,
)
from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_mul, rotate


class DepthCameraTests(unittest.TestCase):
    def test_mount_matches_robot_asset_and_looks_down_65_degrees(self):
        cfg = DepthCameraCfg()
        joint = ET.parse(A3U_SENSOR_URDF).getroot().find("joint[@name='D415_in_torso_joint']")
        self.assertEqual(joint.find("parent").get("link"), cfg.parent_body)
        self.assertEqual(tuple(map(float, joint.find("origin").get("xyz").split())), cfg.mount_position)
        self.assertEqual(tuple(map(float, joint.find("origin").get("rpy").split())), cfg.mount_rpy)
        parent_position = torch.tensor([[0.0, 0.0, 1.0]])
        parent_rotation = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        position, rotation = camera_pose(parent_position, parent_rotation, cfg)
        forward = rotate(rotation, torch.tensor([[0.0, 0.0, 1.0]]))
        expected = torch.tensor([[math.cos(math.radians(65)), 0.0, -math.sin(math.radians(65))]])
        torch.testing.assert_close(forward, expected, atol=1e-6, rtol=0)
        torch.testing.assert_close(position - parent_position, torch.tensor([cfg.mount_position]))
        torch.testing.assert_close(torch.tensor(cfg.optical_quaternion), rotation[0])
        self.assertEqual(cfg.optical_position, cfg.mount_position)
        # The parent is articulated torso, not a fixed pelvis pose.
        yaw = quat_exp(torch.tensor([[0.0, 0.0, math.pi / 2]]))
        position_yaw, rotation_yaw = camera_pose(parent_position, yaw, cfg)
        torch.testing.assert_close(position_yaw - parent_position, rotate(yaw, position - parent_position))
        torch.testing.assert_close(rotate(rotation_yaw, torch.tensor([[0.0, 0.0, 1.0]])), rotate(yaw, forward))

    def test_intrinsics_match_isaac_half_pixel_convention(self):
        cfg = DepthCameraCfg()
        rays = optical_rays(cfg)
        fx, fy, cx, cy = cfg.intrinsics()
        self.assertEqual((cx, cy), (31.5, 17.5))
        self.assertAlmostEqual(2 * math.degrees(math.atan(cfg.width / (2 * fx))), 65)
        self.assertAlmostEqual(2 * math.degrees(math.atan(cfg.height / (2 * fy))), 40)
        k = torch.tensor(cfg.isaac_intrinsic_matrix()).reshape(3, 3)
        v, u = torch.meshgrid(torch.arange(cfg.height), torch.arange(cfg.width), indexing="ij")
        pixel = torch.stack((u + 0.5, v + 0.5, torch.ones_like(u)), dim=-1)
        isaac_optical_rays = pixel @ torch.linalg.inv(k).T
        torch.testing.assert_close(isaac_optical_rays, rays, atol=1e-6, rtol=0)
        custom = replace(cfg, fx=40.0, fy=45.0, cx=30.0, cy=15.0)
        self.assertEqual(custom.intrinsics(), (40.0, 45.0, 30.0, 15.0))
        with self.assertRaises(ValueError):
            replace(cfg, fx=40.0)

    def test_z_depth_is_not_ray_distance_and_invalid_returns_do_not_become_geometry(self):
        cfg = DepthCameraCfg(width=3, height=3, fx=1.0, fy=1.0, cx=1.0, cy=1.0, min_depth=0.1)
        depth = torch.ones(1, 3, 3)
        points, valid = deproject_depth(depth, cfg)
        torch.testing.assert_close(points[0, 0, 0], torch.tensor([-1.0, -1.0, 1.0]))
        self.assertTrue(valid.all())
        torch.testing.assert_close(ray_distance_to_z(points.norm(dim=-1), cfg), depth)
        depth[0, 0, :] = torch.tensor([0.0, float("inf"), float("nan")])
        depth[0, 1, :] = torch.tensor([-1.0, 5.0, 0.09])
        points, valid = deproject_depth(depth, cfg)
        self.assertEqual(valid.sum().item(), 3)
        self.assertTrue(torch.isfinite(points).all())
        self.assertEqual(points[~valid].abs().sum().item(), 0.0)
        with self.assertRaises(ValueError):
            deproject_depth(depth.to(torch.int16), cfg)

    def test_splat_uses_y_rows_x_columns_and_keeps_unknown_separate(self):
        cfg = LocalMapCfg(x_min=0.0, x_max=0.2, y_min=-0.1, y_max=0.1)
        points = torch.tensor(
            [
                [
                    [0.0, -0.1, 0.0],
                    [0.2, 0.1, -0.2],
                    [0.2, 0.1, -0.1],
                    [0.4, 0.1, 9.0],
                    [float("nan"), 0.0, 1.0],
                    [0.1, 0.0, 5.0],
                ]
            ]
        )
        valid = torch.tensor([[True, True, True, True, True, False]])
        result = points_to_height_map(points, valid, cfg)
        self.assertEqual(result.shape, (1, 2, 3, 3))
        self.assertEqual(result[0, 1].sum().item(), 2)
        self.assertEqual(result[0, 0, 0, 0].item(), 0)
        self.assertEqual(result[0, 1, 0, 0].item(), 1)
        self.assertAlmostEqual(result[0, 0, 2, 2].item(), -0.1)
        self.assertEqual(result[0, 1, 1, 1].item(), 0)
        torch.testing.assert_close(cfg.coordinates()[2, 2], torch.tensor([0.2, 0.1]))

    def test_ground_projection_is_invariant_to_world_yaw_and_translation(self):
        camera_cfg, map_cfg = DepthCameraCfg(), LocalMapCfg()
        parent_position = torch.tensor([[0.0, 0.0, 1.0]])
        identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        camera_position, camera_quaternion = camera_pose(parent_position, identity, camera_cfg)
        rays_world = rotate(camera_quaternion[:, None, None], optical_rays(camera_cfg)[None])
        # Intersect the infinite world-z=0 floor. Since optical rays have z=1,
        # the ray parameter is optical Z, not Euclidean distance.
        depth_z = -camera_position[:, 2, None, None] / rays_world[..., 2]
        result = project_depth_to_map(
            depth_z, camera_position, camera_quaternion, parent_position, identity, camera_cfg, map_cfg
        )
        known = result[:, 1].bool()
        self.assertGreater(known.sum().item(), 10)
        self.assertLess(known.sum().item(), map_cfg.nx * map_cfg.ny)
        torch.testing.assert_close(result[:, 0][known], torch.full_like(result[:, 0][known], -1.0))
        yaw = quat_exp(torch.tensor([[0.0, 0.0, 0.63]]))
        translation = torch.tensor([[2.1, -3.2, 0.7]])
        transformed = project_depth_to_map(
            depth_z,
            rotate(yaw, camera_position) + translation,
            quat_mul(yaw, camera_quaternion),
            rotate(yaw, parent_position) + translation,
            yaw,
            camera_cfg,
            map_cfg,
        )
        torch.testing.assert_close(transformed, result, atol=1e-5, rtol=0)

    def test_empty_image_leaves_entire_map_unknown(self):
        camera_cfg, map_cfg = DepthCameraCfg(), LocalMapCfg()
        p = torch.zeros(2, 3)
        q = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
        result = project_depth_to_map(
            torch.zeros(2, camera_cfg.height, camera_cfg.width), p, q, p, q, camera_cfg, map_cfg
        )
        self.assertEqual(result.shape, (2, 2, 15, 21))
        self.assertEqual(result.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
