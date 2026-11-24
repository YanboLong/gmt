r"""用途：
Independent CPU checks for the offline ground/support data audit.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_motion_data_audit.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from tools.audit_motion_data import Criteria, Geometry, ballistic_error, classify, spans


class ClassificationTest(unittest.TestCase):
    def test_span_boundaries(self):
        self.assertEqual(spans(np.array([True, True, False, True])), [(0, 2), (3, 4)])
        self.assertEqual(spans(np.ones(4, dtype=bool), 5), [])

    def classify(self, clearance, z):
        n = len(z)
        com = np.stack((np.zeros(n), np.zeros(n), z), -1)
        return classify(
            np.array(clearance), com, np.zeros(n), np.zeros(n, dtype=bool), np.zeros((n, 29)), 50, Criteria()
        )

    def test_true_ballistic_jump_is_not_missing_support(self):
        t = np.arange(51) / 50
        z = 1 + 5 * t - 9.81 * t**2 / 2
        self.assertLess(ballistic_error(z, 50), 1e-12)
        self.assertEqual(self.classify(np.full(51, 0.3), z), [])

    def test_stationary_suspension_and_short_flight(self):
        parts = self.classify(np.full(51, 0.5), np.ones(51))
        self.assertEqual([p["kind"] for p in parts], ["unsupported_nonballistic"])
        self.assertTrue(parts[0]["strong_evidence"])
        marginal = self.classify(np.full(51, 0.06), np.ones(51))
        self.assertFalse(marginal[0]["strong_evidence"])
        self.assertEqual(self.classify(np.full(20, 0.5), np.ones(20)), [])

    def test_penetration_depth_and_tolerance(self):
        parts = self.classify([0, -0.004, -0.01, -0.12, -0.03, 0], np.ones(6))
        self.assertEqual(len(parts), 1)
        self.assertEqual((parts[0]["start_frame"], parts[0]["end_frame"], parts[0]["worst_frame"]), (2, 4, 3))
        self.assertAlmostEqual(parts[0]["max_depth_m"], 0.12)

    def test_static_support_review_requires_sustained_imbalance(self):
        n = 51
        parts = classify(
            np.zeros(n),
            np.tile([0.3, 0, 0.8], (n, 1)),
            np.full(n, 0.2),
            np.ones(n, dtype=bool),
            np.zeros((n, 29)),
            50,
            Criteria(),
        )
        self.assertEqual([p["kind"] for p in parts], ["static_support_review"])


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom = Geometry()

    def test_training_asset_zero_pose_matches_usd(self):
        g = self.geom
        stage = Usd.Stage.Open(str(g.usd))
        cache = UsdGeom.XformCache()
        rigid = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        root = next(p for p in rigid if p.GetName() == "pelvis_link")
        p, r = g.fk(np.zeros((1, 29)), sorted(g.controlled_joints), np.zeros((1, 3)), np.eye(3)[None])
        self.assertEqual(len(g.controlled_joints), 29)
        self.assertEqual(len(g.colliders), 48)
        for body in rigid:
            local = np.array(cache.GetLocalToWorldTransform(body) * cache.GetLocalToWorldTransform(root).GetInverse())
            i = g.nodes.index(body.GetName())
            np.testing.assert_allclose(p[0, i], local[3, :3], atol=1e-6)
            np.testing.assert_allclose(r[0, i], local[:3, :3].T, atol=1e-6)

    def test_random_fk_against_independent_mujoco_engine(self):
        g = self.geom
        tree = ET.parse(g.urdf).getroot()
        for link in tree.findall("link"):
            for element in list(link):
                if element.tag in {"visual", "collision"}:
                    link.remove(element)
        for joint in tree.findall("joint"):
            if joint.get("name") not in g.controlled_joints:
                joint.set("type", "fixed")
        for old in tree.findall("mujoco"):
            tree.remove(old)
        ET.SubElement(ET.SubElement(tree, "mujoco"), "compiler", fusestatic="false", discardvisual="true")
        model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        data = mujoco.MjData(model)
        rng = np.random.default_rng(42)
        names = sorted(g.controlled_joints)
        q = rng.uniform(-0.5, 0.5, (3, 29))
        root = rng.normal(size=(3, 3))
        root_rot = Rotation.random(3, random_state=rng).as_matrix()
        p, r = g.fk(q, names, root, root_rot)
        for frame in range(3):
            for i, name in enumerate(names):
                data.qpos[model.joint(name).qposadr[0]] = q[frame, i]
            mujoco.mj_forward(model, data)
            for i, name in enumerate(g.nodes):
                body = data.body(name)
                np.testing.assert_allclose(p[frame, i], root[frame] + root_rot[frame] @ body.xpos, atol=1e-8)
                np.testing.assert_allclose(r[frame, i], root_rot[frame] @ body.xmat.reshape(3, 3), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
