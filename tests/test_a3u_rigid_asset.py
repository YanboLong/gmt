r"""用途：
Geometry/FK and contact-filter equivalence of the bundled rigid descriptions.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_a3u_rigid_asset.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    A3U_COLLISION_ASSET_DIR：可选 A3U 描述资源根目录（含 rigid/），默认仓库自带资源。
"""

import importlib.util
import json
import os
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
ASSET = Path(os.environ.get("A3U_COLLISION_ASSET_DIR", ROOT / "source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description")) / "rigid"
spec = importlib.util.spec_from_file_location("build_a3u_rigid_asset", ROOT / "scripts/build_a3u_rigid_asset.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def load_urdf():
    spec = mujoco.MjSpec.from_file(str(ASSET / "urdf/a3u_29dof.urdf"))
    spec.body("pelvis_link").add_freejoint(name="root")
    return spec.compile()


def place(model, data, positions):
    data.qpos[:] = model.qpos0
    for joint in range(model.njnt):
        address = model.jnt_qposadr[joint]
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            data.qpos[address:address + 7] = [0, 0, 1.5, 1, 0, 0, 0]
        else:
            data.qpos[address] = positions[model.joint(joint).name]
    mujoco.mj_forward(model, data)


def penetrating_body_pairs(model, data):
    pairs = {}
    for contact in data.contact:
        if contact.dist >= -1e-6:
            continue
        names = sorted(model.body(model.geom_bodyid[g]).name for g in contact.geom)
        pair = tuple(names)
        pairs[pair] = min(pairs.get(pair, 0.0), float(contact.dist))
    return pairs


class RigidAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = mujoco.MjModel.from_xml_path(str(ASSET / "mjcf/a3u_29dof.xml"))
        cls.urdf = load_urdf()

    def test_urdf_joint_names_and_inertial_frames_match_mjcf(self):
        a, b = self.source, self.urdf
        urdf_links = {link.get("name"): link for link in ET.parse(ASSET / "urdf/a3u_29dof.urdf").getroot().findall("link")}
        generator.validate_source(a)
        self.assertEqual(a.nbody, b.nbody)
        self.assertEqual(a.njnt, b.njnt)
        for body in range(1, a.nbody):
            other = b.body(a.body(body).name).id
            for field in ("body_mass", "body_ipos"):
                np.testing.assert_allclose(getattr(a, field)[body], getattr(b, field)[other], atol=1e-12, rtol=1e-12)
            # Degenerate/zero inertias admit different principal axes. Compare
            # the physical inertia tensor in the body frame, not the axes.
            first, second = np.empty(9), np.empty(9)
            mujoco.mju_quat2Mat(first, a.body_iquat[body])
            mujoco.mju_quat2Mat(second, b.body_iquat[other])
            first = first.reshape(3, 3)
            second = second.reshape(3, 3)
            attributes = urdf_links[a.body(body).name].find("inertial/inertia").attrib
            tensor = np.array([[float(attributes[key]) for key in row]
                               for row in (("ixx", "ixy", "ixz"), ("ixy", "iyy", "iyz"), ("ixz", "iyz", "izz"))])
            expected = first @ np.diag(a.body_inertia[body]) @ first.T
            np.testing.assert_allclose(tensor, expected, atol=1e-14, rtol=1e-14)
            # MuJoCo diagonalizes full tensors again with an iterative eigensolver.
            np.testing.assert_allclose(expected,
                                       second @ np.diag(b.body_inertia[other]) @ second.T,
                                       atol=2e-7, rtol=1e-8)
        joints = {a.joint(j).name for j in range(a.njnt) if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
        self.assertEqual(len(joints), 29)
        self.assertEqual(joints, {b.joint(j).name for j in range(b.njnt) if b.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE})

    def test_native_export_does_not_inherit_newton_proximity_gap(self):
        # A clean zero pose must not accumulate centimetres-distant inactive
        # contacts merely because Newton defaults its query gap to 10 cm.
        for model in (self.source, self.urdf):
            np.testing.assert_array_equal(model.geom_gap, 0)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            self.assertEqual(data.ncon, 0)

    def test_urdf_and_mjcf_share_only_stl_meshes(self):
        urdf = ASSET / 'urdf/a3u_29dof.urdf'
        mjcf = ASSET / 'mjcf/a3u_29dof.xml'
        urdf_files = {(urdf.parent / mesh.get('filename')).resolve()
                      for mesh in ET.parse(urdf).findall('.//mesh')}
        mjcf_files = {(mjcf.parent / mesh.get('file')).resolve()
                      for mesh in ET.parse(mjcf).findall('asset/mesh')}
        self.assertEqual(urdf_files, mjcf_files)
        self.assertEqual(mjcf_files, {p.resolve() for p in (ASSET / 'meshes').glob('*.stl')})
        self.assertTrue(all(p.is_file() and p.suffix == '.stl' for p in mjcf_files))
        self.assertFalse(list((ASSET / 'meshes').rglob('*.obj')))
        for directory in ('visual', 'compiled', 'collision'):
            self.assertFalse((ASSET / 'meshes' / directory).exists())

    def test_compiled_mesh_reference_frames_are_not_applied_twice(self):
        a, b = self.source, self.urdf
        da, db = mujoco.MjData(a), mujoco.MjData(b)
        positions = {a.joint(j).name: 0.17 for j in range(a.njnt) if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
        place(a, da, positions)
        place(b, db, positions)
        self.assertEqual(a.ngeom, b.ngeom)
        for geom in range(a.ngeom):
            other = b.geom(a.geom(geom).name or f"geom_{geom}").id
            self.assertEqual(a.geom_type[geom], b.geom_type[other])
            if a.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                clouds = []
                for model, data, gid in ((a, da, geom), (b, db, other)):
                    mesh = model.geom_dataid[gid]
                    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    points = model.mesh_vert[start:start + count]
                    clouds.append(points @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid])
                self.assertLess(float(cKDTree(clouds[0]).query(clouds[1])[0].max()), 2e-6)
                self.assertLess(float(cKDTree(clouds[1]).query(clouds[0])[0].max()), 2e-6)
            else:
                np.testing.assert_allclose(a.geom_size[geom], b.geom_size[other], atol=1e-12, rtol=0)
                np.testing.assert_allclose(da.geom_xpos[geom], db.geom_xpos[other], atol=1e-12, rtol=0)
                np.testing.assert_allclose(da.geom_xmat[geom], db.geom_xmat[other], atol=1e-12, rtol=0)

    def test_urdf_preserves_contacts_during_joint_rotation(self):
        a, b = self.source, self.urdf
        a.opt.ccd_tolerance = b.opt.ccd_tolerance = 1e-10
        a.opt.ccd_iterations = b.opt.ccd_iterations = 200
        da, db = mujoco.MjData(a), mujoco.MjData(b)
        joints = [j for j in range(a.njnt) if a.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        rng = np.random.default_rng(1907)
        poses = [np.zeros(len(joints))]
        poses.extend(rng.uniform(a.jnt_range[joints, 0], a.jnt_range[joints, 1], (64, len(joints))))
        contacts_seen = 0
        for index, pose in enumerate(poses):
            positions = {a.joint(j).name: value for j, value in zip(joints, pose, strict=True)}
            place(a, da, positions)
            place(b, db, positions)
            first, second = penetrating_body_pairs(a, da), penetrating_body_pairs(b, db)
            contacts_seen += len(first)
            with self.subTest(pose=index):
                self.assertEqual(first.keys(), second.keys())
                for pair in first:
                    self.assertAlmostEqual(first[pair], second[pair], delta=3e-5)
                for body in range(1, a.nbody):
                    other = b.body(a.body(body).name).id
                    np.testing.assert_allclose(da.xpos[body], db.xpos[other], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(da.xmat[body], db.xmat[other], atol=1e-12, rtol=0)
        # Guard against a vacuous pass caused by disabling all self-collision.
        self.assertGreater(contacts_seen, 0)

    def test_usd_changes_only_roll_and_hand_collision_geometry(self):
        from pxr import Usd, UsdPhysics, UsdUtils
        original = Usd.Stage.Open(str(ASSET / 'source/a3u_29dof_legacy.usd'))
        actual = Usd.Stage.Open(str(ASSET / 'usd/a3u_29dof.usd'))
        recipe = json.loads((ASSET / 'source/wrist_clearance.json').read_text())
        hand_recipe = json.loads((ASSET / 'source/hand_collision.json').read_text())
        recipe['collision_meshes'] += hand_recipe['collision_meshes']
        editable = {entry['path'] for entry in recipe['collision_meshes']}
        clones = {entry['path'] + f'_clearance_{i}': entry['path']
                  for entry in recipe['collision_meshes'] for i in range(1, len(entry['vertices']))}
        baseline_paths = {str(p.GetPath()) for p in original.Traverse()}
        self.assertEqual({str(p.GetPath()) for p in actual.Traverse()}, baseline_paths | clones.keys())
        allowed = {'points', 'faceVertexCounts', 'faceVertexIndices', 'extent', 'normals'}
        changed = set()
        for prim in actual.Traverse():
            path = str(prim.GetPath())
            source_path = clones.get(path, path)
            baseline = original.GetPrimAtPath(source_path)
            self.assertEqual(prim.GetAppliedSchemas(), baseline.GetAppliedSchemas())
            self.assertEqual(prim.GetTypeName(), baseline.GetTypeName())
            self.assertEqual([p.GetName() for p in prim.GetProperties()], [p.GetName() for p in baseline.GetProperties()])
            for rel in prim.GetRelationships():
                self.assertEqual(rel.GetTargets(), baseline.GetRelationship(rel.GetName()).GetTargets())
            for attr in prim.GetAttributes():
                if attr.Get() == baseline.GetAttribute(attr.GetName()).Get():
                    continue
                self.assertIn(source_path, editable)
                self.assertIn(attr.GetName(), allowed)
                self.assertTrue(prim.HasAPI(UsdPhysics.CollisionAPI))
                self.assertTrue('wrist_roll_Link/' in path or 'hand_convex' in path)
                changed.add(source_path)
        self.assertEqual(changed, editable)
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(ASSET / 'usd/a3u_29dof.usd'))
        self.assertEqual(len(layers), 1)
        self.assertFalse(assets)
        self.assertFalse(unresolved)

    def test_hand_pieces_are_anatomical_subsets_with_an_open_thumb_web(self):
        from pxr import Usd, UsdGeom
        from scipy.spatial import ConvexHull
        recipe = json.loads((ASSET / 'source/hand_collision.json').read_text())
        old = Usd.Stage.Open(str(ASSET / 'source/a3u_29dof_legacy.usd'))
        new = Usd.Stage.Open(str(ASSET / 'usd/a3u_29dof.usd'))
        cache = UsdGeom.XformCache()
        for entry in recipe['collision_meshes']:
            self.assertEqual(entry['part_names'], ['palm_rear', 'palm_front', 'thumb_base',
                'thumb_proximal', 'thumb_tip', 'finger_0', 'finger_1', 'finger_2', 'finger_3'])
            path = entry['path']
            original = np.asarray(UsdGeom.Mesh(old.GetPrimAtPath(path)).GetPointsAttr().Get())
            eq = ConvexHull(original).equations
            for i in range(len(entry['vertices'])):
                target = path if i == 0 else path + f'_clearance_{i}'
                vertices = np.asarray(UsdGeom.Mesh(new.GetPrimAtPath(target)).GetPointsAttr().Get())
                self.assertLessEqual(len(vertices), 64)
                self.assertLess(np.max(vertices @ eq[:, :3].T + eq[:, 3]), 2e-7)
            # A physical probe in the former thumb web is blocked by the old
            # glove but outside every new piece, in the yaw link frame (metres).
            prim = old.GetPrimAtPath(path)
            body = prim.GetParent().GetParent()
            transform = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
            world = original @ transform[:3, :3] + transform[3, :3]
            probe = np.array([.155, 0., .08])
            eq = ConvexHull(world).equations
            self.assertLess(np.max(eq[:, :3] @ probe + eq[:, 3]), 0)
            for piece in entry['vertices']:
                eq = ConvexHull(piece).equations
                self.assertGreater(np.max(eq[:, :3] @ probe + eq[:, 3]), .005)

    def test_roll_pieces_preserve_local_volume_without_enlarging_original_hulls(self):
        from pxr import Usd, UsdGeom
        from scipy.spatial import ConvexHull
        recipe = json.loads((ASSET / 'source/wrist_clearance.json').read_text())
        old = Usd.Stage.Open(str(ASSET / 'source/a3u_29dof_legacy.usd'))
        new = Usd.Stage.Open(str(ASSET / 'usd/a3u_29dof.usd'))
        rng = np.random.default_rng(99018)
        for entry in recipe['collision_meshes']:
            path = entry['path']
            original = np.asarray(UsdGeom.Mesh(old.GetPrimAtPath(path)).GetPointsAttr().Get())
            hull = ConvexHull(original)
            p = rng.uniform(original.min(0), original.max(0), (30000, 3))
            p = p[np.all(p @ hull.equations[:, :3].T + hull.equations[:, 3] <= 0, axis=1)]
            covered = np.zeros(len(p), bool)
            for i in range(len(entry['vertices'])):
                target = path if i == 0 else path + f'_clearance_{i}'
                vertices = np.asarray(UsdGeom.Mesh(new.GetPrimAtPath(target)).GetPointsAttr().Get())
                self.assertLessEqual(len(vertices), 64)
                self.assertLess(np.max(vertices @ hull.equations[:, :3].T + hull.equations[:, 3]), 2e-7)
                eq = ConvexHull(vertices).equations
                covered |= np.all(p @ eq[:, :3].T + eq[:, 3] <= 1e-9, axis=1)
            self.assertGreater(covered.mean(), .70, f'{path}: excessive collision coverage loss')


if __name__ == '__main__':
    unittest.main()
