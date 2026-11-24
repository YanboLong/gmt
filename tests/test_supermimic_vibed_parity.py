r"""用途：
Differential checks against unmodified vibed sources, using the same A3U FK.

Run with SUPERMIMIC_VIBED_PATH pointing to commit a1508d42. No simulator is
started. The upstream training functions are extracted by AST so importing this
test cannot launch upstream training. These are numerical algorithm checks, not
evidence that a learned policy stands or tracks successfully.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_vibed_parity.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    SUPERMIMIC_VIBED_PATH：用于差分验证的 vibed 上游源码目录，要求 a1508d42；未设置时跳过。
"""

import ast
import importlib.util
import os
import sys
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_supermimic import fixture
from whole_body_tracking.supermimic.learning.algorithm import SuperMimic
from whole_body_tracking.supermimic.mdp.geometry import quat_exp
from whole_body_tracking.supermimic.learning.models import frozen

SOURCE = os.environ.get("SUPERMIMIC_VIBED_PATH")


def upstream():
    package = types.ModuleType("_vibed_oracle")
    package.__path__ = [str(Path(SOURCE) / "supermimic")]
    sys.modules[package.__name__] = package
    result = {}
    for name in ("rotations", "robot", "kinematics", "motion", "mdp", "networks"):
        spec = importlib.util.spec_from_file_location(
            f"{package.__name__}.{name}", Path(package.__path__[0]) / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        result[name] = module
    return SimpleNamespace(**result)


def functions(names, namespace):
    path = Path(SOURCE) / "supermimic/train.py"
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


@unittest.skipUnless(SOURCE, "Set SUPERMIMIC_VIBED_PATH to the pinned reference checkout")
class VibedParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = upstream()

    def source_state(self, state):
        q, dq, root, _ = self.math.layout.unpack(state)
        R = self.up.rotations.quat_to_mat(root[..., [6, 3, 4, 5]])
        return root[..., :3], R, root[..., 7:10], root[..., 10:13], q, dq

    def source_bodies(self, p, R, v, w, q, dq):
        quat = self.up.rotations.mat_to_quat(R)[..., [1, 2, 3, 0]]
        body = self.math.kinematics(torch.cat((p, quat, v, w), -1), q, dq, com_velocity=False)
        return (
            body[..., :3],
            self.up.rotations.quat_to_mat(body[..., [6, 3, 4, 5]]),
            body[..., 7:10],
            body[..., 10:13],
        )

    def setUp(self):
        torch.manual_seed(31)
        self.math, cfg, self.bank, self.seed = fixture(n=2, length=90)
        self.cfg = replace(cfg, horizon=4, world_window=8)
        self.math.default_q.copy_(torch.linspace(-0.15, 0.15, 29))
        self.math.obs_noise.zero_()
        # A moving reference is essential: a constant fixture would hide t/t+1
        # indexing errors and incorrect reference-only goal frames.
        t = torch.arange(90, dtype=torch.float32)
        tensors = self.bank.tensors
        phase = 0.05 * t[:, None] + torch.linspace(-0.5, 0.5, 29)
        tensors["joint_pos"][:] = 0.08 * phase.sin()
        tensors["joint_vel"][:] = 0.2 * phase.cos()
        tensors["body_pos_w"][:, 0, 0] = 0.002 * t
        tensors["body_pos_w"][:, 0, 1] = 0.001 * (0.05 * t).sin()
        tensors["body_pos_w"][:, 0, 2] += 0.002 * (0.03 * t).sin()
        tensors["body_quat_w"][:, 0] = quat_exp(
            torch.stack((0.03 * (0.04 * t).sin(), 0.02 * (0.03 * t).cos(), 0.01 * t), -1)
        )
        tensors["body_lin_vel_w"][:, 0] = torch.stack(
            (torch.full_like(t, 0.1), 0.0025 * (0.05 * t).cos(), 0.003 * (0.03 * t).cos()), -1
        )
        tensors["body_ang_vel_w"][:, 0] = torch.tensor([0.06, -0.03, 0.5])
        self.bank.root_is_com.zero_()
        # Nondegenerate poses/velocities exercise all feature and reward channels.
        state = self.seed["state"]
        state[:, :58] = torch.randn(2, 58) * 0.12
        state[:, 58:61] += torch.randn(2, 3) * 0.04
        state[:, 61:65] = quat_exp(torch.randn(2, 3) * 0.15)
        state[:, 65:] = torch.randn(2, 35) * 0.1
        self.seed["context"][:, 1:] = torch.randn(2, 32) * 0.006
        self.seed["frame"] = torch.tensor([2, 9])
        self.seed["history_state"] = state[:, None].expand(-1, cfg.history_length, -1).clone()
        self.seed["history_context"] = self.seed["context"][:, None].expand(-1, cfg.history_length, -1)
        self.seed["history_motion"] = self.seed["motion"][:, None].expand(-1, cfg.history_length)
        self.seed["history_frame"] = self.seed["frame"][:, None].expand(-1, cfg.history_length)
        refs, _ = self.bank.frames(torch.zeros(90, dtype=torch.long), torch.arange(90), 1)
        ref = self.source_state(refs[:, 0])
        self.motion = object.__new__(self.up.motion.MotionLib)
        m = self.motion
        m.root_p, m.root_R, m.root_v, m.root_w, m.q, m.qd = ref
        m.body_p, m.body_R, m.body_v, m.body_w = self.source_bodies(*ref)
        m.root_v_local = (m.root_R.transpose(-1, -2) @ m.root_v[..., None]).squeeze(-1)
        m.root_w_local = (m.root_R.transpose(-1, -2) @ m.root_w[..., None]).squeeze(-1)
        m.clip_end, m.clip_id = torch.tensor([89]), torch.zeros(90, dtype=torch.long)
        # MDP builds the same 0.9 soft limits from hard limits.
        kin = SimpleNamespace(q_lo=self.math.lower / 0.9, q_hi=self.math.upper / 0.9, forward=self.source_bodies)
        self.mdp = self.up.mdp.MDP(kin, m, self.math.default_q)
        self.mdp.obs_noise.zero_()
        self.alg = SuperMimic(self.math, self.cfg)
        # Local 6D rotations concatenate columns; upstream flattens the 3x2
        # matrix row-wise. This permutation preserves the existing deploy ABI.
        self.obs_p = torch.arange(99)
        self.obs_p[-6:] = torch.tensor([93, 95, 97, 94, 96, 98])
        self.goal_p = torch.arange(730).reshape(10, 73)
        self.goal_p[:, 3:9] = self.goal_p[:, 3:9][:, [0, 2, 4, 1, 3, 5]]
        self.goal_p = self.goal_p.flatten()
        self.goal_shift = torch.zeros(10, 73)
        self.goal_shift[:, 15:44] = -self.math.default_q
        self.goal_shift = self.goal_shift.flatten()
        self.feature_p = torch.arange(71)
        self.feature_p[1:7] = torch.tensor([1, 3, 5, 2, 4, 6])
        self.world_p = torch.cat((self.feature_p, torch.arange(71, 133)))
        self.critic_p = torch.arange(914)
        self.critic_p[:71] = self.feature_p
        self.critic_p[145:151] = torch.tensor([145, 147, 149, 146, 148, 150])
        self.critic_p[184:] = self.goal_p + 184
        self.critic_shift = torch.cat((torch.zeros(184), self.goal_shift))

    def assert_close(self, a, b):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)

    def copy_norm(self, dst, src, permutation=None, shift=0):
        if permutation is None:
            permutation = torch.arange(src.mean.numel())
        with torch.no_grad():
            dst.mean.copy_(src.mean[permutation] + shift)
            dst.var.copy_(src.var[permutation])
            dst.count.copy_(src.count)

    def copy_net(self, dst, src, permutation=None):
        dst.load_state_dict(src.state_dict())
        if permutation is not None:
            with torch.no_grad():
                dst[0].weight.copy_(src[0].weight[:, permutation])

    def models(self):
        n = self.up.networks
        world = n.WorldModel(hidden=self.cfg.world_hidden)
        pi = object.__new__(n.Policy)
        torch.nn.Module.__init__(pi)
        pi.enc = n.mlp(730, list(self.cfg.encoder_hidden), 32)
        pi.dec = n.mlp(1022, list(self.cfg.decoder_hidden), 29)
        pi.obs_norm, pi.goal_norm = n.RunningNorm(99), n.RunningNorm(730)
        critic = n.Critic(914)
        critic.net = n.mlp(914, list(self.cfg.critic_hidden), 1)
        with torch.no_grad():
            pi.dec[-1].weight.mul_(0.01)
            pi.dec[-1].bias.zero_()
            torch.nn.init.normal_(world.net[-1].weight, std=0.001)
        for norm in (world.in_norm, world.out_norm, pi.obs_norm, pi.goal_norm, critic.norm):
            norm.update(torch.randn(100, norm.mean.numel()) * 0.1)
        self.copy_net(self.alg.world.dynamics, world.net, self.world_p)
        self.copy_norm(self.alg.world.input_norm, world.in_norm, self.world_p)
        self.copy_norm(self.alg.world.output_norm, world.out_norm)
        self.copy_net(self.alg.actor.encoder, pi.enc, self.goal_p)
        decoder_p = torch.cat((torch.arange(32), (torch.arange(10)[:, None] * 99 + self.obs_p).flatten() + 32))
        self.copy_net(self.alg.actor.decoder, pi.dec, decoder_p)
        self.copy_norm(self.alg.actor.obs_norm, pi.obs_norm, self.obs_p)
        self.copy_norm(self.alg.actor.goal_norm, pi.goal_norm, self.goal_p, self.goal_shift)
        self.copy_net(self.alg.critic.net, critic.net, self.critic_p)
        self.copy_norm(self.alg.critic.norm, critic.norm, self.critic_p, self.critic_shift)
        return world, pi, critic, decoder_p

    def test_features_reward_and_position_reward_gradient(self):
        state, xi, f = self.seed["state"], self.seed["context"], self.seed["frame"]
        refs, _ = self.bank.frames(self.seed["motion"], f, 11)
        goal = self.math.goal(refs[:, 0], refs[:, 1:])
        S = self.source_state(state)
        self.assert_close(
            self.math.observation(state, xi, refs[:, 0]), self.mdp.obs(S, state[:, -29:], xi, f)[:, self.obs_p]
        )
        self.assert_close(goal, self.motion.goal(f, 10)[:, self.goal_p] + self.goal_shift)
        end_frames = torch.tensor([88, 89])
        end_refs, _ = self.bank.frames(self.seed["motion"], end_frames, 11)
        self.assert_close(
            self.math.goal(end_refs[:, 0], end_refs[:, 1:]),
            self.motion.goal(end_frames, 10)[:, self.goal_p] + self.goal_shift,
        )
        expected = torch.cat(
            (self.mdp.critic_features(S, f, self.up.mdp.normalize_xi(xi)), self.motion.goal(f, 10)), -1
        )
        self.assert_close(
            self.math.critic_features(state, refs[:, 0], goal, xi), expected[:, self.critic_p] + self.critic_shift
        )
        action = torch.randn(2, 29) * 0.1
        local = self.math.reward(state, action, state, refs[:, 0], xi)
        self.assert_close(local, self.mdp.reward(S, f, action, state[:, -29:]))
        self.assert_close(self.math.continuation(state, refs[:, 0]), 1 - self.mdp.soft_termination(S, f))
        # Confirm the actual root-position term supplies a corrective state gradient.
        shifted = refs[:, 0].clone()
        shifted[:, 58] += 0.1
        shifted.requires_grad_()
        term = self.math.reward_terms(state, action, shifted, refs[:, 0], xi)["motion_global_root_pos"]
        grad = torch.autograd.grad(term.sum(), shifted)[0]
        self.assertTrue((grad[:, 58] < 0).all())

    def test_world_rollout_loss_and_parameter_gradients(self):
        world, _, _, _ = self.models()
        B, H = 2, self.cfg.world_window
        state, xi = self.seed["state"], self.seed["context"]
        action = torch.randn(B, H, 29) * 0.1
        target = state[:, None].expand(-1, H, -1).clone()
        target[..., :58] += torch.randn(B, H, 58) * 0.01
        mask = torch.ones(B, H, dtype=torch.bool)
        mask[1, 2:] = False
        batch = dict(
            state=state[:, None].expand_as(target),
            next_state=target,
            action=action,
            context=xi[:, None].expand(-1, H, -1),
            valid=mask,
        )
        local_loss = self.alg.world_loss(batch)[0]
        S = self.source_state(state)
        predictions = []
        for t in range(H):
            S = world.step(S, action[:, t], self.up.mdp.normalize_xi(xi))
            predictions.append(S)
        ns = dict(torch=torch, wm=world, ERR_FLOOR=self.math.error_floor, unflatten_state=self.up.mdp.unflatten_state)
        functions({"_wm_err"}, ns)
        flat_target = self.up.mdp.flatten_state(self.source_state(target))
        expected_loss, _ = ns["_wm_err"](
            tuple(torch.stack([s[i] for s in predictions], 1) for i in range(6)), flat_target, mask
        )
        self.assert_close(local_loss, expected_loss)
        local_loss.backward()
        expected_loss.backward()
        for i, (local, reference) in enumerate(
            zip(self.alg.world.dynamics.parameters(), world.net.parameters(), strict=True)
        ):
            expected = reference.grad[:, self.world_p] if i == 0 else reference.grad
            self.assert_close(local.grad, expected)

    def test_complete_actor_critic_update_against_upstream_function(self):
        world, pi, critic, decoder_p = self.models()
        f, xi, state = self.seed["frame"], self.seed["context"], self.seed["state"]
        source_seed = dict(s=self.up.mdp.flatten_state(self.source_state(state)), xi=xi, f=f, a_prev=state[:, -29:])
        source_hist = {key: value[:, None].expand(-1, 10, *value.shape[1:]) for key, value in source_seed.items()}
        args = SimpleNamespace(
            pi_batch=2,
            gamma=self.cfg.gamma,
            lam=self.cfg.gae_lambda,
            critic_epochs=self.cfg.critic_epochs,
            critic_minibatches=self.cfg.critic_minibatches,
            no_critic=False,
        )
        ns = dict(
            torch=torch,
            nn=torch.nn,
            args=args,
            wm=world,
            pi=pi,
            critic=critic,
            mdp=self.mdp,
            motion=self.motion,
            K=10,
            HZ=4,
            dev="cpu",
            PROFILE=False,
            unflatten_state=self.up.mdp.unflatten_state,
            normalize_xi=self.up.mdp.normalize_xi,
            sample_valid_starts=lambda _: (source_seed, source_hist),
            opt_pi=torch.optim.Adam(pi.parameters(), lr=self.cfg.learning_rate, betas=(0.9, 0.95)),
            opt_v=torch.optim.Adam(critic.parameters(), lr=self.cfg.learning_rate),
        )
        functions({"_imag_step", "_reward_term", "_critic_input", "set_requires_grad", "policy_update"}, ns)
        ns.update(imag_step=ns["_imag_step"], reward_term=ns["_reward_term"], critic_input_c=ns["_critic_input"])
        torch.manual_seed(510)
        result = ns["policy_update"]()
        torch.manual_seed(510)
        with patch.object(self.alg, "sample_valid_starts", return_value=self.seed):
            actual = self.alg.improve_policy(None, self.bank)
        self.assert_close(torch.tensor(actual["actor_loss"]), result[0])
        self.assert_close(torch.tensor(actual["imagination_survival"]), result[-1])
        self.assert_close(self.alg.critic.norm.mean, critic.norm.mean[self.critic_p] + self.critic_shift)
        self.assert_close(self.alg.critic.norm.var, critic.norm.var[self.critic_p])
        self.assert_close(self.alg.critic.norm.count, critic.norm.count)
        for local_net, ref_net, permutation in (
            (self.alg.actor.encoder, pi.enc, self.goal_p),
            (self.alg.actor.decoder, pi.dec, decoder_p),
            (self.alg.critic.net, critic.net, self.critic_p),
        ):
            for i, (local, reference) in enumerate(zip(local_net.parameters(), ref_net.parameters(), strict=True)):
                self.assert_close(local, reference[:, permutation] if i == 0 else reference)
                self.assert_close(local.grad, reference.grad[:, permutation] if i == 0 else reference.grad)

    def test_root_position_reward_alone_reaches_actor_through_world_model(self):
        self.models()
        refs, _ = self.bank.frames(self.seed["history_motion"], self.seed["history_frame"], 1)
        self.seed["history"] = self.math.observation(
            self.seed["history_state"], self.seed["history_context"], refs.squeeze(-2)
        )
        reward_terms = self.math.reward_terms

        def root_only(*args):
            return {"motion_global_root_pos": reward_terms(*args)["motion_global_root_pos"]}

        with (
            patch.object(self.alg, "_reward_terms", side_effect=root_only),
            patch.object(self.alg.critic, "forward", side_effect=lambda x: x.sum(-1) * 0),
            frozen(self.alg.world, self.alg.critic),
        ):
            loss, _ = self.alg.imagine(self.seed, self.bank)
            loss.backward()
        gradients = torch.cat([p.grad.flatten() for p in self.alg.actor.parameters()])
        self.assertTrue(torch.isfinite(gradients).all())
        self.assertGreater(gradients.norm().item(), 1e-9)

    def test_actor_initialization_matches_scaled_default_linear(self):
        # Same construction sequence and RNG as the configurable-size policy;
        # protects against replacing scaled Kaiming uniform with N(0, 0.01).
        torch.manual_seed(73)
        local = type(self.alg.actor)(self.math, self.cfg)
        torch.manual_seed(73)
        encoder = self.up.networks.mlp(730, list(self.cfg.encoder_hidden), 32)
        decoder = self.up.networks.mlp(1022, list(self.cfg.decoder_hidden), 29)
        self.assert_close(local.encoder[-1].weight, encoder[-1].weight)
        self.assert_close(local.decoder[-1].weight, decoder[-1].weight * 0.01)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
