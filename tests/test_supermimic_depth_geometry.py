r"""用途：
Portable map querying must preserve interpolation and policy pose gradients.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_geometry.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest

import torch
import torch.nn.functional as F
from whole_body_tracking.supermimic.mdp.depth_geometry import MIN_QUERY_COVERAGE, _bilinear_sample, query_depth_map
from whole_body_tracking.supermimic.mdp.geometry import quat_exp


class DepthGeometryTests(unittest.TestCase):
    def test_portable_bilinear_matches_grid_sample_values_and_gradients(self):
        generator = torch.Generator().manual_seed(32)
        values = torch.randn(3, 2, 15, 21, generator=generator, dtype=torch.float64).requires_grad_()
        grid = (torch.rand(3, 15, 21, 2, generator=generator, dtype=torch.float64) * 2.6 - 1.3).requires_grad_()
        expected = F.grid_sample(values, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        actual = _bilinear_sample(values, grid)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        weights = torch.randn(actual.shape, generator=generator, dtype=torch.float64)
        wanted = torch.autograd.grad((expected * weights).sum(), (values, grid), retain_graph=True)
        found = torch.autograd.grad((actual * weights).sum(), (values, grid))
        for a, b in zip(found, wanted, strict=True):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)

    def test_heading_shortcut_preserves_query_pose_and_map_gradients(self):
        maps = torch.zeros(2, 2, 15, 21, dtype=torch.float64)
        maps[:, 0] = torch.linspace(-1.0, -0.5, 21)[None, None]
        maps[:, 1, :, :17] = 1
        maps[:, 0] *= maps[:, 1]
        maps.requires_grad_()
        anchor = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64).repeat(2, 1)
        position = torch.tensor([[0.13, -0.12, 0.05], [-0.17, 0.08, 0.1]], dtype=torch.float64, requires_grad=True)
        yaw = torch.tensor([0.2, -0.4], dtype=torch.float64, requires_grad=True)
        rotation = quat_exp(torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), yaw), -1))
        query = torch.cat((position, rotation), -1)
        ordinary = query_depth_map(maps, anchor, query)
        shortcut = query_depth_map(maps, anchor, query, query_is_heading=True)
        torch.testing.assert_close(shortcut, ordinary, atol=1e-12, rtol=1e-12)
        wanted = torch.autograd.grad(ordinary.square().sum(), (position, yaw, maps), retain_graph=True)
        found = torch.autograd.grad(shortcut.square().sum(), (position, yaw, maps))
        for a, b in zip(found, wanted, strict=True):
            torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    def test_unknown_neighbours_never_contribute_zero_ground_height(self):
        maps = torch.zeros(1, 2, 15, 21)
        maps[:, 0, :, 10] = -1
        maps[:, 1, :, 10] = 1
        anchor = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
        query = anchor.clone()
        query[:, 0] = 0.05
        result = query_depth_map(maps, anchor, query, query_is_heading=True)
        visible = result[:, 1] > 1e-6
        self.assertTrue(visible.any())
        torch.testing.assert_close(result[:, 0][visible], torch.ones_like(result[:, 0][visible]))
        self.assertTrue(torch.all(result[:, 0][~visible] == 0))
        self.assertTrue(torch.any((result[:, 1] > 0) & (result[:, 1] < 1)))

    def test_tiny_coverage_has_continuous_bounded_distance_feature(self):
        maps = torch.zeros(1, 2, 15, 21, dtype=torch.float64)
        maps[:, 0, :, 10] = -1.2
        maps[:, 1, :, 10] = 1
        anchor = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
        query = anchor.clone()
        query[:, 0] = 0.0999
        query.requires_grad_()
        result = query_depth_map(maps, anchor, query, query_is_heading=True)
        tiny = (result[:, 1] > 0) & (result[:, 1] < MIN_QUERY_COVERAGE)
        self.assertTrue(tiny.any())
        torch.testing.assert_close(result[:, 0][tiny], 1.2 * result[:, 1][tiny] / MIN_QUERY_COVERAGE)
        self.assertLess(result[:, 0][tiny].abs().max().item(), 0.02)
        gradient = torch.autograd.grad(result[:, 0].sum(), query)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        well_observed = result[:, 1] >= MIN_QUERY_COVERAGE
        torch.testing.assert_close(result[:, 0][well_observed], torch.full_like(result[:, 0][well_observed], 1.2))


if __name__ == "__main__":
    unittest.main()
