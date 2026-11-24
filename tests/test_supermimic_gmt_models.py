r"""用途：
New GMT contracts, torso geometry, and exact reference FSQ values/gradients.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_gmt_models.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from test_supermimic import fixture
from vector_quantize_pytorch import FSQ
from whole_body_tracking.supermimic.learning.config import SuperMimicCfg
from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_inv, rotate
from whole_body_tracking.supermimic.learning.config import GmtDepthSuperMimicCfg, GmtSuperMimicCfg
from whole_body_tracking.supermimic.learning.gmt_models import (
    GmtCritic,
    GmtMotionPolicy,
    GmtTerrainCritic,
    GmtTerrainMotionPolicy,
    MotionFSQ,
)
from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout, GmtTrackingMath, gmt_rotation_6d
from whole_body_tracking.supermimic.learning.models import WorldModel


def gmt_fixture(n=2):
    old_math, _, _, old_seed = fixture(n=n)
    math = GmtTrackingMath(
        GmtStateLayout(),
        old_math.default_q,
        old_math.lower,
        old_math.upper,
        kinematics=old_math.kinematics,
    )
    cfg = GmtSuperMimicCfg(
        world_hidden=(32, 32),
        encoder_hidden=(32,),
        decoder_hidden=(32,),
        critic_hidden=(32,),
        compile_kernels=False,
        amp_dtype="none",
    )
    state = old_seed["state"]
    context = torch.zeros(n, 121)
    context[:, 0] = 0.75
    refs = state[:, None].repeat(1, 10, 1)
    return math, cfg, state, context, refs


def matrix(quaternion):
    # Independent matrix reference, with matrix columns formed from rotated axes.
    axes = torch.eye(3, dtype=quaternion.dtype, device=quaternion.device)
    return torch.stack([rotate(quaternion, axis) for axis in axes], -1)


class GmtModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.math, self.cfg, self.state, self.context, self.refs = gmt_fixture()

    def test_separate_contract_dimensions_and_unchanged_old_defaults(self):
        layout = self.math.layout
        self.assertEqual(
            (layout.physical_dim, layout.state_dim, layout.feature_dim, layout.delta_dim), (71, 100, 71, 70)
        )
        self.assertEqual(
            (layout.observation_dim, layout.actor_goal_frame_dim, layout.critic_goal_frame_dim), (93, 64, 73)
        )
        self.assertEqual(layout.context_dim, 121)
        self.cfg.validate()
        GmtDepthSuperMimicCfg().validate()
        self.assertEqual(self.cfg.world_only_iterations, 500)
        self.assertEqual(GmtDepthSuperMimicCfg().world_only_iterations, 0)
        self.assertEqual(SuperMimicCfg().latent_dim, 32)
        with self.assertRaisesRegex(RuntimeError, "actor_goal"):
            self.math.goal(self.state, self.refs)

    def test_proprio_uses_absolute_q_and_does_not_read_privileged_context_or_reference(self):
        state = self.state.clone()
        state[:, :29] = torch.randn(2, 29)
        state[:, 29:58] = torch.randn(2, 29)
        state[:, 68:71] = torch.tensor([0.2, -0.3, 0.4])
        state[:, 71:] = torch.randn(2, 29)
        observation = self.math.observation(state, self.context, self.state)
        torch.testing.assert_close(observation[:, :29], state[:, :29])
        torch.testing.assert_close(observation[:, 29:58], state[:, 29:58] * 0.05)
        torch.testing.assert_close(observation[:, 58:61], torch.tensor([[0.0, 0.0, -1.0]]).expand(2, -1))
        torch.testing.assert_close(observation[:, 61:64], state[:, 68:71])
        torch.testing.assert_close(observation[:, 64:], state[:, 71:])
        contaminated = self.math.observation(state, self.context + 1000, self.state * torch.nan)
        torch.testing.assert_close(contaminated, observation)
        noise = self.math.noisy_observation(state, self.context, self.state) - observation
        self.assertTrue((noise.abs() <= self.math.obs_noise + 1e-6).all())
        self.assertEqual(noise[:, 64:].abs().sum().item(), 0)

    def test_context_layout_and_log_scales_match_reference(self):
        context = torch.zeros(2, 121)
        context[:, 0] = 1.2
        context[:, 1:30] = 0.01
        context[:, 30:33] = 0.05
        context[:, 33:92] = math.log(1.2)
        context[:, 92:] = math.log(2.0)
        torch.testing.assert_close(self.math.normalize_context(context), torch.ones_like(context))
        # Appended domain parameters must not replace COM in the old FK convention.
        self.math.reward_body_velocity = "center_of_mass"
        state = self.state.clone()
        state[:, 68:71] = torch.tensor([1.0, 0.0, 0.0])
        expected = self.math.kinematics(*self._kinematics_args(state), context[:, :33], com_velocity=True)
        torch.testing.assert_close(self.math.bodies(state, context), expected)

    def _kinematics_args(self, state):
        q, dq, root, _ = self.math.layout.unpack(state)
        return root, q, dq

    def test_rotation_6d_is_reference_row_interleaved_and_world_features_match(self):
        quaternion = quat_exp(torch.randn(3, 3))
        expected = matrix(quaternion)[..., :, :2].reshape(3, 6)
        torch.testing.assert_close(gmt_rotation_6d(quaternion), expected)
        identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        torch.testing.assert_close(gmt_rotation_6d(identity), torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]))
        torch.testing.assert_close(self.math.features(self.state)[:, 1:7], gmt_rotation_6d(identity).expand(2, -1))

    def test_torso_only_fk_matches_full_fk_and_its_gradients(self):
        state = self.state.clone()
        state[:, :58] = torch.randn(2, 58) * 0.2
        state[:, 61:65] = quat_exp(torch.randn(2, 3))
        state[:, 65:71] = torch.randn(2, 6)
        fast_state, full_state = state.requires_grad_(), state.detach().clone().requires_grad_()
        fast = self.math.anchor(fast_state)
        full = self.math.bodies(full_state)[:, self.math.anchor_index]
        torch.testing.assert_close(fast, full)
        weight = torch.randn_like(fast)
        (fast * weight).sum().backward()
        (full * weight).sum().backward()
        torch.testing.assert_close(fast_state.grad, full_state.grad)

    def test_actor_and_critic_goal_exact_order_and_current_torso_relative_orientation(self):
        refs = self.refs.clone()
        refs[:, :, :29] = torch.arange(10)[None, :, None] * 0.01
        refs[:, :, 29:58] = 0.2
        refs[:, :, 58] = torch.arange(10)[None] * 0.1
        state = self.state.clone()
        waist_pitch = self.math.kinematics.joint_names.index("waist_pitch_joint")
        state[:, waist_pitch] = 0.4
        actor = self.math.actor_goal(state, refs).reshape(2, 10, 64)
        critic = self.math.critic_goal(state, refs).reshape(2, 10, 73)
        torch.testing.assert_close(actor[..., :29], refs[..., :29])
        torch.testing.assert_close(actor[..., 29:58], refs[..., 29:58])
        anchor, target = self.math.anchor(state), self.math.anchor(refs)
        relative_matrix = matrix(anchor[:, None, 3:7]).transpose(-1, -2) @ matrix(target[..., 3:7])
        torch.testing.assert_close(actor[..., 58:], relative_matrix[..., :, :2].reshape(2, 10, 6))
        torch.testing.assert_close(critic[..., :58], actor[..., :58])
        torch.testing.assert_close(critic[..., -6:], actor[..., -6:])
        torch.testing.assert_close(
            critic[..., 58:61], rotate(quat_inv(anchor[:, None, 3:7]), target[..., :3] - anchor[:, None, :3])
        )
        torch.testing.assert_close(critic[..., 61:64], rotate(quat_inv(target[..., 3:7]), target[..., 7:10]))
        torch.testing.assert_close(critic[..., 64:67], rotate(quat_inv(target[..., 3:7]), target[..., 10:13]))
        features = self.math.critic_features(state, refs[:, 0], critic.flatten(-2), self.context)
        self.assertEqual(features.shape, (2, 1002))
        self.assertEqual(GmtCritic(self.math, self.cfg)(features).shape, (2,))

    def test_actor_goal_changes_with_torso_but_ignores_global_xy(self):
        initial = self.math.actor_goal(self.state, self.refs)
        bent = self.state.clone()
        bent[:, self.math.kinematics.joint_names.index("waist_yaw_joint")] = 0.5
        changed = self.math.actor_goal(bent, self.refs)
        self.assertGreater((initial - changed).abs().max().item(), 0.1)
        shifted = self.state.clone()
        shifted[:, 58:60] += 100.0
        torch.testing.assert_close(self.math.actor_goal(shifted, self.refs), initial)

    def test_torso_not_pelvis_drives_termination_rewards_and_diagnostics(self):
        bent = self.state.clone()
        bent[:, self.math.kinematics.joint_names.index("waist_pitch_joint")] = 1.5
        self.assertTrue(self.math.terminated(bent, self.state).all())
        old_math, _, _, _ = fixture()
        self.assertFalse(old_math.terminated(bent, self.state).any())
        diagnostics = {}
        action = torch.zeros(2, 29)
        terms = self.math.reward_terms(self.state, action, bent, self.state, diagnostics=diagnostics)
        self.assertGreater(diagnostics["error_anchor_rot"].min().item(), 1.4)
        self.assertLess(terms["motion_global_root_ori"].max().item(), 1e-7)
        exact = self.state.clone().requires_grad_()
        reward = self.math.reward(self.state, action, exact, self.state)
        torch.testing.assert_close(reward, torch.full((2,), 0.1))
        reward.sum().backward()
        self.assertTrue(torch.isfinite(exact.grad).all())

    def test_world_model_observes_all121_context_channels(self):
        world = WorldModel(self.math, self.cfg)
        self.assertEqual(world.input_norm.mean.numel(), 221)
        action = torch.randn(2, 29)
        context = torch.randn(2, 121)
        world.observe(self.state, action, context, self.state)
        expected = torch.cat((self.math.features(self.state), action, self.math.normalize_context(context)), -1).mean(0)
        torch.testing.assert_close(world.input_norm.mean, expected)
        torch.testing.assert_close(world(self.state, action, context)[:, :71], self.state[:, :71])

    def test_fsq_matches_reference_forward_and_straight_through_gradient(self):
        custom = MotionFSQ()
        reference = FSQ(levels=[9] * 20, return_indices=False)
        values = torch.randn(7, 40, requires_grad=True)
        other = values.detach().clone().requires_grad_()
        actual = custom(values)
        expected, _ = reference(other.reshape(7, 2, 20))
        expected = expected.reshape(7, 40)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        weights = torch.randn_like(values)
        (actual * weights).sum().backward()
        (expected * weights).sum().backward()
        torch.testing.assert_close(values.grad, other.grad, rtol=0, atol=0)
        torch.testing.assert_close(actual * 4, (actual * 4).round(), rtol=0, atol=0)

    def test_policy_split_uses_same_fsq_and_terrain_branch_remains_independent(self):
        cfg = GmtDepthSuperMimicCfg(
            encoder_hidden=(32,),
            decoder_hidden=(32,),
            critic_hidden=(32,),
            terrain_hidden=(16,),
            compile_kernels=False,
            amp_dtype="none",
        )
        goal = self.math.actor_goal(self.state, self.refs)
        history = self.math.observation(self.state, self.context, self.state)[:, None].repeat(1, 10, 1)
        torch.manual_seed(42)
        flat = GmtMotionPolicy(self.math, cfg)
        torch.manual_seed(42)
        terrain = GmtTerrainMotionPolicy(self.math, cfg, 18)
        features = torch.randn(2, 18)
        torch.testing.assert_close(terrain(history, goal, features), flat(history, goal))
        self.assertEqual(flat.decoder[0].in_features, 970)
        self.assertEqual(terrain.decoder[0].in_features, 1002)
        token = terrain.encode_motion(goal)
        terrain(history, goal, features).sum().backward()
        self.assertGreater(terrain.decoder[0].weight.grad[:, -32:].abs().sum().item(), 0)
        with torch.no_grad():
            terrain.decoder[0].weight[:, -32:].normal_(std=0.1)
        before, after = terrain(history, goal, features), terrain(history, goal, features + 1)
        self.assertGreater((before - after).abs().max().item(), 1e-7)
        torch.testing.assert_close(token, terrain.encode_motion(goal))
        restored = GmtTerrainMotionPolicy(self.math, cfg, 18)
        restored.load_state_dict(copy.deepcopy(terrain.state_dict()))
        torch.testing.assert_close(restored(history, goal, features), before)
        critic_goal = self.math.critic_goal(self.state, self.refs)
        critic_input = self.math.critic_features(self.state, self.state, critic_goal, self.context)
        critic = GmtTerrainCritic(self.math, cfg, 18)
        torch.testing.assert_close(critic(critic_input, features), critic(torch.cat((critic_input, features), -1)))

    def test_fsq_onnx_cpu_equivalence(self):
        import onnxruntime as ort

        values = torch.randn(1, 40)
        quantizer = MotionFSQ()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fsq.onnx"
            torch.onnx.export(
                quantizer,
                (values,),
                path,
                input_names=["latent"],
                output_names=["token"],
                opset_version=18,
                dynamo=False,
            )
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            actual = session.run(None, {"latent": values.numpy()})[0]
        np.testing.assert_allclose(actual, quantizer(values).numpy(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
