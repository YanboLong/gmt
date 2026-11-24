r"""用途：
A3U rigid collision regressions across MJCF, URDF, and runtime USD.

These tests do not need a3_deploy, training data, Isaac Kit, or a GPU. The local
waist/wrist/ankle baseline was independently checked against legacy training USD.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_a3u_collision_parity.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    A3U_COLLISION_ASSET_DIR：可选 A3U 描述资源根目录（含 rigid/），默认仓库自带资源。
"""
from __future__ import annotations

import ast
from collections import Counter
import itertools
import os
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/whole_body_tracking/whole_body_tracking"
ASSET = Path(os.environ.get("A3U_COLLISION_ASSET_DIR", SOURCE / "assets/a3_ultra_description"))
RIGID = ASSET / "rigid"


def policy_names():
    for node in ast.parse((SOURCE / "robots/a3u_names.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "JOINT_ORDER" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("Missing explicit 29-joint policy order")


NAMES = policy_names()
# Representative normal standing posture, in the public policy joint order.
STAND = np.array([-.1311, -.1311, 0, .0056, -.0056, 0, -.0348, .0348, 0,
                  .2468, .2468, .3, .3, -.1204, -.1204, .12, -.12, -.0078,
                  .0078, 0, 0, .8, .8, 0, 0, 0, 0, 0, 0])


def urdf_model():
    path = RIGID / "urdf/a3u_29dof.urdf"
    spec = mujoco.MjSpec.from_file(str(path))
    spec.compiler.fusestatic = False
    spec.compiler.discardvisual = True
    spec.body("pelvis_link").add_freejoint(name="test_floating_root")
    return spec.compile()


def usd_model():
    import newton
    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/envs/env_0/Robot", "Xform")
    root.GetReferences().AddReference(str(RIGID / "usd/a3u_29dof.usd"))
    physics = root.GetVariantSets().GetVariantSet("Physics")
    if "mujoco" in physics.GetVariantNames():
        physics.SetVariantSelection("mujoco")
    builder = newton.ModelBuilder()
    builder.add_usd(stage, enable_self_collisions=True, load_visual_shapes=False, load_sites=False)
    model = builder.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, use_mujoco_contacts=True)
    return solver.mj_model


def resolve_name(model, name, kind):
    count = model.njnt if kind == "joint" else model.nbody
    lookup = model.joint if kind == "joint" else model.body
    ids = [i for i in range(count) if lookup(i).name == name or lookup(i).name.endswith("_" + name)]
    if len(ids) != 1:
        raise AssertionError(f"Expected exactly one {kind} {name!r}, got {ids}")
    return ids[0]


def named_data(model, q):
    data = mujoco.MjData(model)
    for name, angle in zip(NAMES, q):
        data.qpos[model.jnt_qposadr[resolve_name(model, name, "joint")]] = angle
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    assert len(free) == 1
    adr = model.jnt_qposadr[free[0]]
    data.qpos[adr:adr+7] = (0, 0, 3, 1, 0, 0, 0)
    mujoco.mj_fwdPosition(model, data)
    return data


def local_groups(model):
    groups = {"waist": {"pelvis_link", "waist_yaw_Link", "waist_roll_Link", "torso_Link"}}
    for side in ("left", "right"):
        groups[f"{side}_wrist"] = {f"{side}_{part}_Link" for part in ("elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")}
        groups[f"{side}_ankle"] = {f"{side}_{part}_Link" for part in ("knee", "ankle_pitch", "ankle_roll")}
    return {name: {resolve_name(model, body, "body") for body in bodies} for name, bodies in groups.items()}


def local_contacts(model, data, groups):
    result = []
    for contact in data.contact:
        bodies = set(int(model.geom_bodyid[g]) for g in contact.geom)
        if contact.dist < -1e-6:
            for region, group in groups.items():
                if bodies <= group:
                    result.append((region, tuple(model.body(b).name for b in bodies), -float(contact.dist)))
    return result


def rotation_cases(reference):
    yield "zero", np.zeros(29)
    yield "stand", STAND.copy()
    index = {name: i for i, name in enumerate(NAMES)}
    groups = [["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]]
    groups += [[f"{side}_wrist_{axis}_joint" for axis in ("roll", "pitch", "yaw")] for side in ("left", "right")]
    groups += [[f"{side}_ankle_{axis}_joint" for axis in ("pitch", "roll")] for side in ("left", "right")]
    for group in groups:
        axes = [np.linspace(*reference.joint(j).range, 7) for j in group]
        for values in itertools.product(*axes):
            q = STAND.copy()
            for name, angle in zip(group, values): q[index[name]] = angle
            yield f"{group[0]}:{values}", q


def convex_support(model, data, geom, directions):
    """Support of the actual compiled collider, including importer remeshing."""
    local = directions @ data.geom_xmat[geom].reshape(3, 3)
    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        support = (model.mesh_vert[start:start+count] @ local.T).max(axis=0)
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        support = np.full(len(directions), size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        support = size[1] * np.abs(local[:, 2]) + size[0] * np.linalg.norm(local[:, :2], axis=1)
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        support = np.abs(local) @ size
    else:
        raise AssertionError(f"Unexpected collision type {kind}")
    return support + directions @ data.geom_xpos[geom]


def colliders(model, body):
    return np.flatnonzero((model.geom_bodyid == body) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0)))


def effective_body_pairs(model, body_ids):
    """Actual MuJoCo mask/exclude/weld/parent rules, on nonempty bodies only."""
    excluded = set(map(int, model.exclude_signature))
    filter_parent = not (model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
    pairs = set()
    for name_a, name_b in itertools.combinations(sorted(body_ids), 2):
        a, b = body_ids[name_a], body_ids[name_b]
        lo, hi = sorted((a, b))
        if (lo << 16 | hi) in excluded: continue
        wa, wb = int(model.body_weldid[a]), int(model.body_weldid[b])
        if wa == wb: continue
        if filter_parent and (model.body_parentid[wa] == wb or model.body_parentid[wb] == wa): continue
        for ga, gb in itertools.product(colliders(model, a), colliders(model, b)):
            if (model.geom_contype[ga] & model.geom_conaffinity[gb]) or (model.geom_contype[gb] & model.geom_conaffinity[ga]):
                pairs.add((name_a, name_b)); break
    return pairs


class A3URigidCollisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mjcf = mujoco.MjModel.from_xml_path(str(RIGID / "mjcf/a3u_29dof.xml"))
        cls.urdf = urdf_model()
        cls.usd = usd_model()
        # Diagnose the geometry itself, independent of the Newton CPU BVH
        # cache issue. Production models keep their original solver flags.
        for model in (cls.mjcf, cls.urdf, cls.usd):
            model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)

    def test_all_formats_preserve_collision_primitives_and_active_joints(self):
        expected = {int(mujoco.mjtGeom.mjGEOM_MESH): 72, int(mujoco.mjtGeom.mjGEOM_CYLINDER): 3}
        for label, model in (("mjcf", self.mjcf), ("urdf", self.urdf), ("usd_newton", self.usd)):
            with self.subTest(format=label):
                ids = np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0))
                self.assertEqual(dict(Counter(map(int, model.geom_type[ids]))), expected)
                self.assertEqual(np.count_nonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE), 29)
                for name in NAMES: resolve_name(model, name, "joint")

    def test_target_wrist_pairs_and_waist_ankles_have_no_internal_penetration(self):
        cases = list(rotation_cases(self.mjcf))
        for label, model in (("mjcf", self.mjcf), ("urdf", self.urdf), ("usd_newton", self.usd)):
            groups = local_groups(model)
            for case, q in cases:
                contacts = local_contacts(model, named_data(model, q), groups)
                # Wrist yaw may physically contact the forearm at folded
                # limits. Only the requested roll/yaw interference is repaired.
                contacts = [c for c in contacts if 'wrist' not in c[0] or
                            (any(n.endswith('wrist_roll_Link') for n in c[1]) and
                             any(n.endswith('wrist_yaw_Link') for n in c[1]))]
                self.assertFalse(contacts, f"{label} {case}: {contacts}")

    def test_wrist_pairs_remain_collision_enabled(self):
        for model in (self.mjcf, self.urdf, self.usd):
            names = [model.body(b).name for b in range(1, model.nbody) if len(colliders(model, b))]
            allowed = effective_body_pairs(model, {n: model.body(n).id for n in names})
            for side in ('left', 'right'):
                roll = model.body(resolve_name(model, f'{side}_wrist_roll_Link', 'body')).name
                yaw = model.body(resolve_name(model, f'{side}_wrist_yaw_Link', 'body')).name
                self.assertIn(tuple(sorted((roll, yaw))), allowed)

    def test_importers_preserve_full_convex_collision_surfaces(self):
        from scipy.optimize import linear_sum_assignment

        rng = np.random.default_rng(131)
        directions = np.concatenate([np.eye(3), -np.eye(3), rng.normal(size=(58, 3))])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        for q in (np.zeros(29), STAND, STAND + np.linspace(-.05, .05, 29)):
            source = named_data(self.mjcf, q)
            for label, model in (("urdf", self.urdf), ("usd_newton", self.usd)):
                target = named_data(model, q)
                for body in range(1, self.mjcf.nbody):
                    ids = colliders(self.mjcf, body)
                    if not len(ids): continue
                    name = self.mjcf.body(body).name
                    other = colliders(model, resolve_name(model, name, "body"))
                    self.assertEqual(len(ids), len(other), f"{label}/{name}")
                    expected = np.stack([convex_support(self.mjcf, source, g, directions) for g in ids])
                    actual = np.stack([convex_support(model, target, g, directions) for g in other])
                    costs = np.abs(expected[:, None, :] - actual[None, :, :]).max(axis=2)
                    rows, cols = linear_sum_assignment(costs)
                    self.assertLess(float(costs[rows, cols].max()), 3e-6, f"{label}/{name}: collider changed")

    def test_collision_filter_graph_has_no_extra_disabled_body_pairs(self):
        names = [self.mjcf.body(b).name for b in range(1, self.mjcf.nbody) if len(colliders(self.mjcf, b))]
        source = effective_body_pairs(self.mjcf, {n: resolve_name(self.mjcf, n, "body") for n in names})
        self.assertTrue(source, "Robot self-collision must remain enabled")
        for label, model in (("urdf", self.urdf), ("usd_newton", self.usd)):
            actual = effective_body_pairs(model, {n: resolve_name(model, n, "body") for n in names})
            self.assertEqual(actual, source, f"{label}: collision filter graph changed")

    def test_all_formats_preserve_mass_com_and_body_frame_inertia(self):
        for body in range(1, self.mjcf.nbody):
            name = self.mjcf.body(body).name
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, self.mjcf.body_iquat[body])
            rotation = rotation.reshape(3, 3)
            expected = rotation @ np.diag(self.mjcf.body_inertia[body]) @ rotation.T
            for model in (self.urdf, self.usd):
                other = resolve_name(model, name, 'body')
                np.testing.assert_allclose(model.body_mass[other], self.mjcf.body_mass[body], atol=1e-10, rtol=1e-8)
                np.testing.assert_allclose(model.body_ipos[other], self.mjcf.body_ipos[body], atol=1e-10, rtol=1e-8)
                matrix = np.empty(9)
                # Newton restores float32 inertia frames; normalize the
                # quaternion as MuJoCo's XML compiler does on import.
                quaternion = model.body_iquat[other]
                mujoco.mju_quat2Mat(matrix, quaternion / np.linalg.norm(quaternion))
                matrix = matrix.reshape(3, 3)
                actual = matrix @ np.diag(model.body_inertia[other]) @ matrix.T
                # URDF writes the full tensor exactly (checked separately),
                # then MuJoCo's iterative eigensolver diagonalizes it again.
                tolerance = 2e-7 if model is self.urdf else 1e-10
                np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
