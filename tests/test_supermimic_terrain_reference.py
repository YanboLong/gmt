r"""用途：
Terrain-reference alignment, collision-derived soles, and low-step leg IK.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_terrain_reference.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest

import torch
from test_supermimic import fixture
from whole_body_tracking.robots.a3u import A3U_CFG
from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_mul, rotate
from whole_body_tracking.supermimic.mdp.terrain import TerrainMap
from whole_body_tracking.supermimic.mdp.terrain_reference import TerrainReferenceAdapter


class TerrainReferenceTests(unittest.TestCase):
    def setUp(self):
        self.math, _, _, seed = fixture()
        self.refs = seed["state"][:1, None].expand(1, 31, -1).clone()
        q, _, _, _ = self.math.layout.unpack(self.refs)
        for index, name in enumerate(self.math.kinematics.joint_names):
            q[..., index] = A3U_CFG.init_state.joint_pos[name]
        self.terrain = TerrainMap(torch.zeros(1, 201, 201), [-1, -1], 0.01)
        self.adapter = TerrainReferenceAdapter(self.math, self.terrain)
        # Put the actual bottom collision sphere 2 mm above the plane.
        _, _, root, _ = self.math.layout.unpack(self.refs)
        root[..., 2] -= self.adapter.foot_surface(self.refs)[..., 2].amin() - 0.002

    def test_align_uses_reset_xy_and_heading_and_rotates_velocities(self):
        origin = torch.tensor([[2.0, -3.0, 99.0, 0.0, 0.0, 0.0, 1.0]])
        rotation = quat_exp(torch.tensor([[0.0, 0.0, 0.7]]))
        origin[:, 3:7] = rotation
        shifted = self.refs.clone()
        _, _, root, _ = self.math.layout.unpack(shifted)
        root[..., :3] = rotate(rotation[:, None], root[..., :3])
        root[..., :2] += origin[:, None, :2]
        root[..., 3:7] = quat_mul(rotation[:, None], root[..., 3:7])
        root[..., 7:10] = rotate(rotation[:, None], torch.tensor([0.2, 0.1, 0.0]))
        root[..., 10:13] = rotate(rotation[:, None], torch.tensor([0.1, 0.0, 0.2]))
        result = self.adapter.align(shifted, origin)
        _, _, aligned_root, _ = self.math.layout.unpack(result)
        torch.testing.assert_close(aligned_root[..., :7], self.math.layout.unpack(self.refs)[2][..., :7])
        torch.testing.assert_close(aligned_root[..., 7:10], torch.tensor([0.2, 0.1, 0.0]).expand(1, 31, 3))
        torch.testing.assert_close(aligned_root[..., 10:13], torch.tensor([0.1, 0.0, 0.2]).expand(1, 31, 3))

    def test_flat_terrain_is_exact_identity_and_uses_collision_sphere_bottoms(self):
        result = self.adapter.adapt(self.refs, torch.tensor([0]), trim=4)
        torch.testing.assert_close(result, self.refs[:, 4:-4], rtol=0, atol=0)
        q, _, root, _ = self.math.layout.unpack(self.refs)
        ankle_pos, ankle_ori = self.adapter._feet(root, q)
        self.assertEqual(self.adapter.sphere_centers.shape, (2, 13, 3))
        self.assertEqual(self.adapter.foot_surface(self.refs).shape, (1, 31, 2, 65, 3))
        centers = ankle_pos[..., None, :] + rotate(ankle_ori[..., None, :], self.adapter.sphere_centers)
        expected_bottom = (centers[..., 2] - self.adapter.sphere_radii).amin()
        torch.testing.assert_close(self.adapter.foot_surface(self.refs)[..., 2].amin(), expected_bottom)
        self.assertLess(expected_bottom.item(), ankle_pos[..., 2].amin().item() - 0.06)

    def test_foot_jacobian_matches_finite_difference(self):
        q, _, root, _ = self.math.layout.unpack(self.refs[:, 0])
        pos, _, jac, _ = self.adapter._feet(root, q, jacobian=True)
        for column in (0, 2, 5, 8, 11):
            shifted = q.clone()
            shifted[:, self.adapter.leg_indices[column]] += 1e-3
            measured = (self.adapter._feet(root, shifted)[0] - pos) / 1e-3
            torch.testing.assert_close(jac[..., column], measured, atol=5e-4, rtol=1e-2)

    def test_flat_motion_keeps_original_velocities_in_mixed_terrain_batch(self):
        heights = self.terrain.heights.expand(2, -1, -1).clone()
        heights[1, 101:, :] = 0.04
        adapter = TerrainReferenceAdapter(self.math, TerrainMap(heights, [-1, -1], 0.01))
        mixed = self.refs.expand(2, -1, -1).clone()
        _, dq, root, _ = self.math.layout.unpack(mixed)
        dq[0] = 0.13  # Source velocities need not equal this short window's finite difference.
        root[0, :, 7:10] = torch.tensor([0.1, 0.2, 0.3])
        result = adapter.adapt(mixed, torch.tensor([0, 1]), trim=4)
        torch.testing.assert_close(result[0], mixed[0, 4:-4], rtol=0, atol=0)
        self.assertGreater((result[1, :, :29] - mixed[1, 4:-4, :29]).abs().amax().item(), 0.1)

    def test_different_foot_levels_adjust_leg_joints_for_up_and_down_steps(self):
        for height in (0.04, -0.04):
            # The y boundary puts only the left foot on the changed tread.
            self.terrain.heights.zero_()
            self.terrain.heights[:, 101:, :] = height
            result = self.adapter.adapt(self.refs, torch.tensor([0]), trim=4)
            self.assertTrue(torch.isfinite(result).all())
            self.assertGreater((result[..., :29] - self.refs[:, 4:-4, :29]).abs().amax().item(), 0.1)
            self.assertLess(self.adapter.last_metrics["ik_position_residual_m"].item(), 0.001)
            self.assertGreater(self.adapter.last_metrics["minimum_foot_clearance_m"].item(), 0.001)
            # No upper-body posture is changed by the leg IK.
            upper = [i for i in range(29) if i not in self.adapter.leg_indices]
            torch.testing.assert_close(result[..., upper], self.refs[:, 4:-4, upper])

    def test_fixed_smoothing_is_batch_boundary_independent_and_velocities_match(self):
        self.terrain.heights[:, :, 100:] = 0.04
        q, dq, root, _ = self.math.layout.unpack(self.refs)
        root[..., 0] = torch.linspace(-0.4, 0.4, self.refs.shape[1])
        root[..., 7] = (0.8 / (self.refs.shape[1] - 1)) / self.math.dt
        complete = self.adapter.adapt(self.refs, torch.tensor([0]), trim=0)
        piece = self.adapter.adapt(self.refs[:, 6:25], torch.tensor([0]), trim=4)
        torch.testing.assert_close(piece, complete[:, 10:21], rtol=1e-5, atol=1e-5)
        q, dq, root, _ = self.math.layout.unpack(complete)
        torch.testing.assert_close(dq[:, 1:-1], (q[:, 2:] - q[:, :-2]) / (2 * self.math.dt))
        torch.testing.assert_close(root[:, 1:-1, 7:10], (root[:, 2:, :3] - root[:, :-2, :3]) / (2 * self.math.dt))
        # A 4 cm step is spread over several frames, not one root-height jump.
        self.assertLess((root[:, 1:, 2] - root[:, :-1, 2]).abs().max().item(), 0.02)
        self.assertTrue(torch.isfinite(complete).all())

    def test_short_and_long_requests_keep_the_same_source_velocity_before_steps(self):
        # The nine-frame reset/reward request is wholly flat. The imagination
        # request reaches a step later, outside this frame's smoothing support.
        refs = self.refs[:, :1].expand(-1, 41, -1).clone()
        _, dq, root, _ = self.math.layout.unpack(refs)
        root[..., 0] = torch.arange(41) * 0.02 - 0.6
        root[..., 7:10] = torch.tensor([0.8, 0.02, -0.03])
        dq[:] = 0.13
        self.terrain.heights[:, :, 120:] = 0.04
        short = self.adapter.adapt(refs[:, :9], torch.tensor([0]), trim=4)
        long = self.adapter.adapt(refs, torch.tensor([0]), trim=4)
        torch.testing.assert_close(short[:, 0], long[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(short[:, 0], refs[:, 4], rtol=0, atol=0)
        upper = [i for i in range(29) if i not in self.adapter.leg_indices]
        actual_q, actual_dq, actual_root, _ = self.math.layout.unpack(long)
        source_q, source_dq, source_root, _ = self.math.layout.unpack(refs[:, 4:-4])
        torch.testing.assert_close(actual_dq[..., upper], source_dq[..., upper], rtol=0, atol=0)
        torch.testing.assert_close(
            actual_dq[:, 1:-1] - source_dq[:, 1:-1],
            ((actual_q - source_q)[:, 2:] - (actual_q - source_q)[:, :-2]) / (2 * self.math.dt),
        )
        position_correction = actual_root[..., :3] - source_root[..., :3]
        torch.testing.assert_close(
            actual_root[:, 1:-1, 7:10] - source_root[:, 1:-1, 7:10],
            (position_correction[:, 2:] - position_correction[:, :-2]) / (2 * self.math.dt),
        )

    def test_map_boundary_is_reported_and_missing_padding_is_rejected(self):
        out_of_map = self.refs.clone()
        self.math.layout.unpack(out_of_map)[2][..., 0] = 2.0
        self.adapter.adapt(out_of_map, torch.tensor([0]), trim=4)
        self.assertEqual(self.adapter.last_metrics["terrain_coverage"].item(), 0)
        with self.assertRaisesRegex(ValueError, "padding"):
            self.adapter.adapt(self.refs[:, :2], torch.tensor([0]))


if __name__ == "__main__":
    unittest.main()
