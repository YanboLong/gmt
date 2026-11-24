r"""用途：
Passive-foot state, native spring and FK contracts without a simulator job.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_passive_feet.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest

import mujoco
import numpy as np
import torch

from whole_body_tracking.robots.a3u import A3U_CFG, JOINT_ORDER
from whole_body_tracking.robots.a3u_passive import A3U_PASSIVE_CFG, PASSIVE_JOINT_NAMES
from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_inv, rotate
from whole_body_tracking.supermimic.learning.config import GmtSuperMimicCfg
from whole_body_tracking.supermimic.learning.gmt_models import GmtCritic, GmtMotionPolicy
from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.learning.models import WorldModel
from whole_body_tracking.supermimic.mdp.passive_kinematics import MJCF, PassiveA3UKinematics
from whole_body_tracking.supermimic.mdp.reference import ReferenceBank


class PassiveFootTest(unittest.TestCase):
    def test_material_bindings_resolve_after_robot_is_referenced(self):
        import runpy
        from pathlib import Path
        from pxr import Usd

        validate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/validate_a3u_asset.py"))
        for variant in ("mujoco", "physics", "physx"):
            with self.subTest(variant=variant):
                stage = Usd.Stage.CreateInMemory()
                root = stage.DefinePrim("/World/envs/env_0/Robot", "Xform")
                root.GetReferences().AddReference(str(validate["path"]))
                root.GetVariantSets().GetVariantSet("Physics").SetVariantSelection(variant)
                self.assertEqual(validate["validate_material_bindings"](stage, root), 66)
                # A missing binding or a dangling material must fail validation.
                binding = stage.GetPrimAtPath(root.GetPath().AppendChild("Geometry")).GetRelationship(
                    "material:binding:physics"
                )
                binding.SetTargets([])
                with self.assertRaisesRegex(AssertionError, "Unresolved physics material"):
                    validate["validate_material_bindings"](stage, root)
                binding.SetTargets([root.GetPath().AppendChild("MissingMaterial")])
                with self.assertRaisesRegex(AssertionError, "Missing physics material"):
                    validate["validate_material_bindings"](stage, root)

    @classmethod
    def setUpClass(cls):
        cls.kin = PassiveA3UKinematics()
        cls.mj = mujoco.MjModel.from_xml_path(str(MJCF))

    def fixture(self):
        layout = GmtStateLayout(33, 14, active_joints=29, mass_bodies=34)
        math = GmtTrackingMath(layout, torch.zeros(33), self.kin.q_lo, self.kin.q_hi, kinematics=self.kin)
        root = torch.zeros(2, 13)
        root[:, 2], root[:, 6] = 1.0, 1.0
        state = layout.pack(torch.zeros(2, 29), torch.zeros(2, 29), root, torch.zeros(2, 29))
        context = torch.zeros(2, 133)
        context[:, 0] = 0.75
        return math, state, context

    def test_policy_is_blind_to_passive_joints_but_world_model_observes_them(self):
        math, state, context = self.fixture()
        changed = state.clone()
        changed[:, 29:33] = 0.03
        changed[:, 62:66] = 0.4
        self.assertEqual(state.shape[-1], 108)
        self.assertEqual(math.layout.delta_dim, 78)
        torch.testing.assert_close(math.observation(state, context, state), math.observation(changed, context, state))
        self.assertFalse(torch.equal(math.features(state), math.features(changed)))
        self.assertEqual(math.features(state).shape[-1], 79)
        refs = state[:, None].expand(-1, 10, -1)
        goal = math.actor_goal(state, refs)
        self.assertEqual(goal.shape, (2, 640))
        cfg = GmtSuperMimicCfg(
            world_hidden=(32,), encoder_hidden=(32,), decoder_hidden=(32,), critic_hidden=(32,),
            compile_kernels=False, amp_dtype="none",
        )
        policy, world, critic = GmtMotionPolicy(math, cfg), WorldModel(math, cfg), GmtCritic(math, cfg)
        action = policy(math.observation(state, context, state)[:, None].expand(-1, 10, -1), goal)
        self.assertEqual(action.shape, (2, 29))
        self.assertEqual(world.inputs(state, action, context).shape, (2, 241))
        predicted = world(changed, action, context)
        torch.testing.assert_close(predicted[:, :79], changed[:, :79])
        torch.testing.assert_close(predicted[:, 79:], action)
        critic_goal = math.critic_goal(state, refs)
        features = math.critic_features(state, state, critic_goal, context)
        self.assertEqual(features.shape, (2, 1022))
        loss = critic(features).square().mean() + world(predicted, action, context).square().mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in world.parameters() if p.grad is not None))

    def test_reference_bank_appends_zero_passive_coordinates(self):
        math, state, _ = self.fixture()
        tensors = dict(
            joint_pos=torch.rand(5, 29), joint_vel=torch.rand(5, 29),
            body_pos_w=torch.zeros(5, 14, 3), body_quat_w=torch.zeros(5, 14, 4),
            body_lin_vel_w=torch.zeros(5, 14, 3), body_ang_vel_w=torch.zeros(5, 14, 3),
        )
        tensors["body_quat_w"][..., 3] = 1
        bank = ReferenceBank(tensors, torch.tensor([0, 5]), torch.tensor([5]), math.layout, self.kin, ["link"])
        refs, _ = bank.frames(torch.tensor([0]), torch.tensor([0]), 3)
        q, dq, _, previous = math.layout.unpack(refs)
        torch.testing.assert_close(q[0, :, :29], tensors["joint_pos"][:3])
        torch.testing.assert_close(dq[0, :, :29], tensors["joint_vel"][:3])
        self.assertEqual(previous.shape[-1], 29)
        self.assertEqual(q[..., 29:].count_nonzero().item(), 0)
        self.assertEqual(dq[..., 29:].count_nonzero().item(), 0)

    def test_world_model_fullgraph_keeps_passive_outputs_and_active_action_gradient(self):
        math, state, context = self.fixture()
        cfg = GmtSuperMimicCfg(world_hidden=(16,), compile_kernels=False, amp_dtype="none")
        model = WorldModel(math, cfg)
        # A nonzero final layer exercises the dynamics gradient, beyond the
        # identity-state initialization used when a world model is first made.
        torch.nn.init.normal_(model.dynamics[-1].weight, std=0.01)
        action = torch.randn(2, 29, requires_grad=True)
        expected = model(state, action, context)
        expected_gradient = torch.autograd.grad(expected.square().sum(), action)[0]
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        actual = compiled(state, action, context)
        actual_gradient = torch.autograd.grad(actual.square().sum(), action)[0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_gradient, expected_gradient)
        self.assertEqual(actual.shape, (2, 108))

    def test_fk_pose_and_velocity_match_mujoco_for_full_simulated_tree(self):
        rng = np.random.default_rng(71)
        fk, model = self.kin.double(), self.mj
        try:
            for _ in range(3):
                q = torch.tensor(rng.uniform(-0.3, 0.3, 33))
                dq = torch.tensor(rng.normal(size=33))
                root = torch.tensor(rng.normal(size=13))
                root[3:7] = quat_exp(root[3:6])
                data = mujoco.MjData(model)
                data.qpos[:3] = root[:3]
                data.qpos[3:7] = root[[6, 3, 4, 5]]
                data.qvel[:3] = root[7:10]
                data.qvel[3:6] = rotate(quat_inv(root[3:7]), root[10:13])
                for j, name in enumerate(fk.joint_names):
                    joint = model.joint(name)
                    data.qpos[joint.qposadr[0]] = q[j]
                    data.qvel[joint.dofadr[0]] = dq[j]
                mujoco.mj_forward(model, data)
                result = fk(root, q, dq, com_velocity=False)
                for i, name in enumerate(fk.body_names):
                    body = model.body(name).id
                    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                    mujoco.mj_jacBody(model, data, jp, jr, body)
                    np.testing.assert_allclose(result[i, :3], data.xpos[body], atol=2e-7)
                    np.testing.assert_allclose(result[i, 7:10], jp @ data.qvel, atol=5e-7)
                    np.testing.assert_allclose(result[i, 10:13], jr @ data.qvel, atol=5e-7)
                    dot = np.dot(result[i, 3:7].numpy(), data.xquat[body][[1, 2, 3, 0]])
                    self.assertAlmostEqual(abs(float(dot)), 1.0, places=6)
        finally:
            fk.float()

    def test_collision_clearance_accounts_for_passive_feet(self):
        fk = self.kin
        root = torch.zeros(4, 13)
        root[:, 2], root[:, 6] = 1.0, 1.0
        root[:, 3:7] = quat_exp(torch.tensor([[0., 0., 0.], [1.5, 0., 0.], [0., 1.5, 0.], [-1.1, .4, .2]]))
        q = (fk.q_lo + fk.q_hi)[None] / 2
        q = q.expand(4, -1).clone()
        q[:, 29:] = fk.q_hi[29:]
        z = fk.collision_min_z(root, q)
        root[:, 2] += 0.01 - z
        torch.testing.assert_close(fk.collision_min_z(root, q), torch.full((4,), 0.01), atol=3e-7, rtol=0)
        # Independently project MuJoCo's world-space collision geometry. Mesh
        # vertices must lie above our conservative bounding-box support plane.
        model = self.mj
        for row in range(4):
            data = mujoco.MjData(model)
            data.qpos[:3] = root[row, :3]
            data.qpos[3:7] = root[row, [6, 3, 4, 5]]
            for i, name in enumerate(fk.joint_names):
                data.qpos[model.joint(name).qposadr[0]] = q[row, i]
            mujoco.mj_forward(model, data)
            minima = []
            for g in range(model.ngeom):
                if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                    continue
                center, rot, size = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3), model.geom_size[g]
                kind = model.geom_type[g]
                if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                    minimum = center[2] - size[0]
                elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    minimum = center[2] - abs(rot[2, 2]) * size[1] - size[0]
                elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                    minimum = center[2] - np.abs(rot[2]) @ size
                elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[g]
                    first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    vertices = model.mesh_vert[first : first + count]
                    minimum = center[2] + (vertices @ rot[2]).min()
                elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    axis = abs(rot[2, 2])
                    minimum = center[2] - axis * size[1] - np.sqrt(max(0, 1 - axis * axis)) * size[0]
                else:
                    self.fail(f"Unexpected collision shape {kind}")
                minima.append(minimum)
            self.assertGreaterEqual(min(minima), 0.01 - 2e-6)
        q.requires_grad_()
        fk.collision_min_z(root, q).sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_native_spring_is_not_duplicated_by_pd_and_old_asset_is_unchanged(self):
        from pxr import Usd

        cfg = A3U_PASSIVE_CFG.actuators["passive_foot_springs"]
        self.assertEqual(cfg.stiffness, 0)
        self.assertEqual(cfg.damping, 0)
        self.assertEqual(A3U_CFG.joint_ordering, JOINT_ORDER)
        self.assertEqual(len(A3U_CFG.joint_ordering), 29)
        self.assertNotIn("passive_foot_springs", A3U_CFG.actuators)
        stage = Usd.Stage.Open(A3U_PASSIVE_CFG.spawn.usd_path)
        stage.SetEditTarget(stage.GetSessionLayer())
        stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("mujoco")
        joints = {prim.GetName(): prim for prim in stage.Traverse() if prim.GetName() in PASSIVE_JOINT_NAMES}
        for name in PASSIVE_JOINT_NAMES:
            joint = self.mj.joint(name)
            self.assertAlmostEqual(joints[name].GetAttribute("mjc:stiffness").Get(), self.mj.jnt_stiffness[joint.id])
            self.assertAlmostEqual(joints[name].GetAttribute("mjc:damping").Get(), self.mj.dof_damping[joint.dofadr[0]])


if __name__ == "__main__":
    unittest.main()
