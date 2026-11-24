r"""用途：
Native MuJoCo geometry checks: depth stairs must not become a convex hull.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_gmt_terrain_collision.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest
from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco
import numpy as np
from test_supermimic_depth_algorithm import module

terrain = module("mdp.terrain")
collision = module("gmt_terrain_collision")


def box_model(boxes):
    xml = Element("mujoco")
    world = SubElement(xml, "worldbody")
    for bounds in boxes:
        position, size = (bounds[:3] + bounds[3:]) / 2, (bounds[3:] - bounds[:3]) / 2
        SubElement(world, "geom", type="box", pos=" ".join(map(str, position)), size=" ".join(map(str, size)))
    model = mujoco.MjModel.from_xml_string(tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class GmtTerrainCollisionTests(unittest.TestCase):
    def test_native_box_rays_match_every_tread_and_vertical_riser(self):
        for kind in ("flat", "random_steps", "stairs", "inverted_pyramid"):
            with self.subTest(kind=kind):
                mesh, _ = terrain.stepped_tile_mesh(kind, seed=7)
                boxes = collision.stepped_mesh_boxes(mesh)
                model, data = box_model(boxes)
                self.assertTrue(np.all(model.geom_type == mujoco.mjtGeom.mjGEOM_BOX))
                # Face centroids avoid edge ambiguity. Probe both the top and
                # every outward vertical step face of the authoritative mesh.
                valid = mesh.face_normals[:, 2] >= -1e-8
                points, normals = mesh.triangles_center[valid], mesh.face_normals[valid]
                errors = []
                geom_id = np.zeros(1, dtype=np.int32)
                for point, normal in zip(points, normals, strict=True):
                    distance = mujoco.mj_ray(model, data, point + normal * 0.03, -normal, None, True, -1, geom_id)
                    errors.append(abs(distance - 0.03))
                self.assertLess(max(errors), 1e-7)
                if kind == "flat":
                    self.assertEqual(len(boxes), 1)
                if kind == "inverted_pyramid":
                    self.assertEqual(len(boxes), 41)

    def test_usd_newton_mujoco_exports_boxes_and_preserves_pyramid_pit(self):
        import newton
        import warp as wp
        from pxr import Usd, UsdGeom

        mesh, _ = terrain.stepped_tile_mesh("inverted_pyramid")
        boxes = collision.stepped_mesh_boxes(mesh)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        collision.author_box_colliders(stage, "/World/terrain", boxes)
        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        self.assertEqual(len(builder.shape_type), len(boxes))
        self.assertTrue(all(value == newton.GeoType.BOX for value in builder.shape_type))
        # The sphere is below the highest surrounding stair ring but above
        # the true pit floor. A convexified terrain would collide here.
        body = builder.add_link(xform=wp.transform(wp.vec3(6, 6, 0.1), wp.quat_identity()))
        builder.add_joint_free(body)
        builder.add_shape_sphere(body, radius=0.05)
        model = builder.finalize(device="cpu")
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, use_mujoco_contacts=True)
        solver.mj_data.qpos[:3] = (6.0, 6.0, 0.1)
        mujoco.mj_forward(solver.mj_model, solver.mj_data)
        # Native broad-phase can retain a positive-distance contact candidate;
        # the important invariant is no penetration into a convexified lid.
        if solver.mj_data.ncon:
            self.assertGreaterEqual(float(solver.mj_data.contact.dist.min()), 0.049999)
        self.assertFalse(np.any(solver.mj_model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
        self.assertEqual(np.count_nonzero(solver.mj_model.geom_type == mujoco.mjtGeom.mjGEOM_BOX), len(boxes))
        # Lowering the sphere 8 cm must now contact the real floor at z=0.
        solver.mj_data.qpos[2] = 0.02
        mujoco.mj_forward(solver.mj_model, solver.mj_data)
        self.assertGreater(solver.mj_data.ncon, 0)
        self.assertAlmostEqual(float(solver.mj_data.contact.dist[0]), -0.03, places=6)

    def test_unsupported_sloped_tread_fails_instead_of_approximating_collision(self):
        mesh, _ = terrain.stepped_tile_mesh("flat")
        mesh.vertices[:, 2] += 0.05 * mesh.vertices[:, 0]
        with self.assertRaises(ValueError):
            collision.stepped_mesh_boxes(mesh)


if __name__ == "__main__":
    unittest.main()
