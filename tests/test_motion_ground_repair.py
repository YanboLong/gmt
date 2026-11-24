r"""用途：
CPU geometric and temporal regression checks for motion ground repair.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_motion_ground_repair.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.audit_motion_data import Criteria
from tools.repair_motion_ground import RepairGeometry, angular_velocity, smooth_lift


class GroundRepairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = RepairGeometry()
        cls.names = sorted(cls.g.controlled_joints)
        cls.g.prepare(cls.names)

    def test_surface_projection_matches_independent_audit_method(self):
        rng = np.random.default_rng(817)
        q = rng.uniform(-0.4, 0.4, (5, 29))
        root = rng.normal(size=(5, 3))
        rotation = Rotation.random(5, random_state=rng).as_matrix()
        pos, rot = self.g.fk(q, self.names, root, rotation)
        surface = self.g.surface(pos, rot)
        audit = self.g.measure(q, self.names, root, rotation, Criteria())[0]
        np.testing.assert_allclose(surface[:, :, 2].min(1), audit, atol=1e-12)
        four = self.g.surface(pos, rot, samples=4)
        np.testing.assert_allclose(four[:, :, 2].min(1), audit, atol=1e-12)

    def test_contact_point_jacobian_against_finite_differences(self):
        rng = np.random.default_rng(812)
        q = rng.uniform(-0.4, 0.4, (2, 29))
        root = np.zeros((2, 3))
        rotation = Rotation.random(2, random_state=rng).as_matrix()
        zero = np.zeros((2, 13))
        pos, rot, points = self.g.evaluate(q, root, rotation, zero)
        nodes = [v["node"] for v in self.g.colliders]
        local = np.einsum("ngji,ngj->ngi", rot[:, nodes], points - pos[:, nodes])
        jac = self.g.jacobian(points, nodes, pos, rot)
        for axis in range(13):
            perturbed = zero.copy()
            perturbed[:, axis] += 1e-6
            pp, rr, _ = self.g.evaluate(q, root, rotation, perturbed)
            next_points = pp[:, nodes] + np.einsum("ngij,ngj->ngi", rr[:, nodes], local)
            np.testing.assert_allclose((next_points - points) / 1e-6, jac[:, :, :, axis], atol=1e-6)

    def test_smooth_lift_resolves_penetration_with_bounded_added_speed(self):
        clearance = np.full(101, 0.01)
        clearance[48:53] = -0.10
        lift = smooth_lift(clearance, 50)
        self.assertGreaterEqual((clearance + lift).min(), 0.002 - 1e-7)
        self.assertLessEqual(abs(np.diff(lift) * 50).max(), 0.8 + 1e-5)
        self.assertLess(lift.max(), 0.12)

    def test_clear_trajectory_needs_no_lift(self):
        np.testing.assert_array_equal(smooth_lift(np.full(40, 0.2), 50), np.zeros(40))

    def test_world_angular_velocity(self):
        fps = 50
        t = np.arange(100) / fps
        rotation = Rotation.from_rotvec(np.c_[0 * t, 0 * t, 0.7 * t]).as_matrix()[:, None]
        expected = np.tile([0, 0, 0.7], (100, 1, 1))
        np.testing.assert_allclose(angular_velocity(rotation, fps), expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
