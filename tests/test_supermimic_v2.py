r"""用途：
Independent FK and v2 control/data-path checks. CPU only, no simulation steps.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_v2.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import torch
from test_supermimic import fixture, transition
from whole_body_tracking.supermimic.learning.algorithm import SuperMimic
from whole_body_tracking.supermimic.evaluation import ClipResults, evaluate_clips, write_report
from whole_body_tracking.supermimic.mdp.geometry import heading, quat_exp, quat_mul, rotate
from whole_body_tracking.supermimic.mdp.kinematics import URDF, USD, A3UKinematics
from whole_body_tracking.supermimic.learning.models import RunningNorm, WorldModel, frozen
from whole_body_tracking.supermimic.mdp.reference import ReferenceBank, motion_velocity_modes
from whole_body_tracking.supermimic.learning.replay import ReplayBuffer
from whole_body_tracking.supermimic.runner import EpisodeStatistics, SuperMimicRunner, validate_checkpoint
from whole_body_tracking.supermimic.learning.sampling import ReturnSampler
from whole_body_tracking.tasks.supermimic import mdp
from whole_body_tracking.tasks.supermimic.env_cfg import A3USuperMimicEnvCfg
from whole_body_tracking.utils.helpers import as_xyzw_quats
from whole_body_tracking.utils.motion_data import load_motion_arrays


def transform_state(layout, state, yaw, translation):
    q, dq, root, previous = layout.unpack(state)
    return layout.pack(
        q,
        dq,
        torch.cat(
            (
                rotate(yaw, root[..., :3]) + translation,
                quat_mul(yaw, root[..., 3:7]),
                rotate(yaw, root[..., 7:10]),
                rotate(yaw, root[..., 10:13]),
            ),
            -1,
        ),
        previous,
    )


class KinematicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fk = A3UKinematics().double()
        # Independent URDF parser and kinematics engine. Remove only geometry,
        # retain joint origins/axes; fuse neither links nor active joints.
        tree = ET.parse(URDF).getroot()
        for link in tree.findall("link"):
            for element in list(link):
                if element.tag in ("visual", "collision"):
                    link.remove(element)
        for joint in tree.findall("joint"):
            if joint.get("name") not in cls.fk.joint_names:
                joint.set("type", "fixed")
        for old in tree.findall("mujoco"):
            tree.remove(old)
        extension = ET.SubElement(tree, "mujoco")
        ET.SubElement(extension, "compiler", fusestatic="false", discardvisual="true")
        cls.model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))

    def test_fk_pose_and_link_velocity_against_mujoco_jacobians(self):
        rng = np.random.default_rng(113)
        fk, model = self.fk, self.model
        data = mujoco.MjData(model)
        for _ in range(4):
            q, dq = torch.from_numpy(rng.uniform(-0.4, 0.4, (2, 29)))
            for i, name in enumerate(fk.joint_names):
                joint = model.joint(name)
                data.qpos[joint.qposadr[0]] = q[i]
                data.qvel[joint.dofadr[0]] = dq[i]
            mujoco.mj_forward(model, data)  # FK only; never mj_step.
            root = torch.from_numpy(rng.normal(size=13))
            root[3:7] = quat_exp(root[3:6])
            result = fk(root, q, dq, com_velocity=False)
            for i, name in enumerate(fk.body_names):
                body_id = model.body(name).id
                jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, jp, jr, body_id)
                local_pos = torch.from_numpy(data.xpos[body_id].copy())
                offset = rotate(root[3:7], local_pos)
                orientation = quat_mul(root[3:7], torch.from_numpy(data.xquat[body_id][[1, 2, 3, 0]].copy()))
                vel = (
                    root[7:10]
                    + torch.cross(root[10:13], offset, dim=-1)
                    + rotate(root[3:7], torch.from_numpy(jp @ data.qvel))
                )
                omega = root[10:13] + rotate(root[3:7], torch.from_numpy(jr @ data.qvel))
                torch.testing.assert_close(result[i, :3], root[:3] + offset, atol=2e-7, rtol=2e-7)
                torch.testing.assert_close(result[i, 7:10], vel, atol=2e-7, rtol=2e-7)
                torch.testing.assert_close(result[i, 10:13], omega, atol=2e-7, rtol=2e-7)
                self.assertAlmostEqual(abs(torch.dot(result[i, 3:7], orientation).item()), 1, places=6)

    def test_com_conversion_and_fk_gradients(self):
        fk = self.fk
        torch.manual_seed(18)
        root = torch.randn(2, 13, dtype=torch.double)
        root[:, 3:7] = quat_exp(root[:, 3:6])
        q = (torch.randn(2, 29, dtype=torch.double) * 0.2).requires_grad_()
        dq = torch.randn_like(q)
        context = torch.zeros(2, 33, dtype=torch.double)
        context[:, -3:] = torch.tensor([0.02, -0.01, 0.03])
        link = fk(root, q, dq, com_velocity=False)
        body = fk(root, q, dq, context)
        expected = link[..., 7:10] + torch.cross(
            link[..., 10:13], rotate(link[..., 3:7], fk.com + fk.torso_mask * context[:, None, -3:]), dim=-1
        )
        torch.testing.assert_close(body[..., 7:10], expected)
        torch.testing.assert_close(fk.root_from_com(body[:, 0]), root)
        # Check all analytical joint-position derivatives against finite differences.
        self.assertTrue(torch.autograd.gradcheck(lambda x: fk(root, x, dq, context), (q,), atol=2e-5))

    def test_position_only_fk_preserves_values_and_gradients(self):
        torch.manual_seed(57)
        root = torch.randn(2, 3, 13, dtype=torch.double)
        root[..., 3:7] = quat_exp(root[..., 3:6])
        root.requires_grad_()
        q = (torch.randn(2, 3, 29, dtype=torch.double) * 0.2).requires_grad_()
        dq = torch.randn_like(q)
        expected = self.fk(root, q, dq, com_velocity=False)[..., :3]
        actual = self.fk.positions(root, q)
        weights = torch.randn_like(actual)
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad((actual * weights).sum(), (root, q))
        expected_grad = torch.autograd.grad((expected * weights).sum(), (root, q))
        for a, b in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(a, b)

    def test_urdf_chain_agrees_with_training_usd_zero_pose(self):
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.Open(str(USD))
        cache = UsdGeom.XformCache()
        transforms = {
            prim.GetName(): cache.GetLocalToWorldTransform(prim)
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        }
        base_inverse = transforms["pelvis_link"].GetInverse()
        root = torch.zeros(13, dtype=torch.double)
        root[6] = 1
        result = self.fk(root, torch.zeros(29, dtype=torch.double), torch.zeros(29, dtype=torch.double))
        for i, name in enumerate(self.fk.body_names):
            relative = transforms[name] * base_inverse
            pos = torch.tensor(list(relative.ExtractTranslation()), dtype=torch.double)
            quat = relative.ExtractRotationQuat()
            rotation = torch.tensor([*quat.GetImaginary(), quat.GetReal()], dtype=torch.double)
            torch.testing.assert_close(pos, result[i, :3], atol=1e-7, rtol=1e-7)
            self.assertAlmostEqual(abs(torch.dot(rotation, result[i, 3:7]).item()), 1, places=6)


class CompactModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.math, self.cfg, self.bank, self.seed = fixture()

    def test_full_trajectory_critic_fk_waits_until_after_actor_backward(self):
        algorithm = SuperMimic(self.math, self.cfg)
        seed = dict(self.seed)
        for key in ("state", "context", "motion", "frame"):
            seed["history_" + key] = seed[key][:, None].expand(-1, 10, *seed[key].shape[1:])
        actor_stepped = False
        calls = []
        critic_features, step = self.math.critic_features, algorithm._step

        def checked_features(state, *args):
            calls.append(torch.is_grad_enabled())
            # Full-trajectory FK must not overlap the live BPTT graph.
            if torch.is_grad_enabled():
                self.assertEqual(state.shape, seed["state"].shape)
            else:
                self.assertTrue(actor_stepped)
                self.assertEqual(state.shape[1:], seed["state"].shape)
            return critic_features(state, *args)

        def checked_step(module, *args):
            nonlocal actor_stepped
            result = step(module, *args)
            if module is algorithm.actor:
                actor_stepped = True
            return result

        with (
            patch.object(algorithm, "sample_valid_starts", return_value=seed),
            patch.object(self.math, "critic_features", side_effect=checked_features),
            patch.object(algorithm, "_critic_features", side_effect=checked_features),
            patch.object(algorithm, "_step", side_effect=checked_step),
        ):
            result = algorithm.improve_policy(None, self.bank)
        self.assertEqual(calls, [True, False])
        self.assertEqual(algorithm.critic.norm.count.item(), (self.cfg.horizon + 1) * len(seed["state"]))
        self.assertTrue(np.isfinite(list(result.values())).all())

    def test_chunked_critic_features_preserve_clamped_reference_goals(self):
        seed = self.seed
        refs, _ = self.bank.frames(seed["motion"], torch.tensor([58, 59]), 14)
        states = seed["state"].expand(4, -1, -1).clone().requires_grad_()
        context = seed["context"]
        with torch.no_grad():
            expected = torch.stack(
                [
                    self.math.critic_features(
                        states[t], refs[:, t], self.math.goal(refs[:, t], refs[:, t + 1 : t + 11]), context
                    )
                    for t in range(4)
                ]
            )
        # Cover eager/compiled paths, full chunks and a smaller remainder.
        for compile_kernels in (False, True):
            algorithm = SuperMimic(
                self.math, replace(self.cfg, compile_kernels=compile_kernels, compile_backend="aot_eager")
            )
            for max_states in (3, 6):
                with self.subTest(compile_kernels=compile_kernels, max_states=max_states):
                    actual = algorithm.critic_batch((states, refs, context), max_states=max_states)
                    torch.testing.assert_close(actual, expected)
                    self.assertFalse(actual.requires_grad)

    def test_norm_matches_population_and_restores(self):
        values = torch.randn(19, 7)
        norm = RunningNorm(7)
        norm.update(values[:3])
        norm.update(values[3:])
        torch.testing.assert_close(norm.mean, values.mean(0))
        torch.testing.assert_close(norm.var, values.var(0, unbiased=False))
        restored = RunningNorm(7)
        restored.load_state_dict(norm.state_dict())
        torch.testing.assert_close(norm(values), restored(values))
        self.assertEqual(restored.count, 19)

    def test_yaw_equivariance_and_actor_has_no_global_position(self):
        math, seed = self.math, self.seed
        state = seed["state"] + torch.randn_like(seed["state"]) * 0.1
        root = math.layout.unpack(state)[2]
        root[:, 3:7] = quat_exp(torch.randn(2, 3) * 0.2)
        yaw = heading(quat_exp(torch.tensor([0.0, 0.0, 1.3])))
        translation = torch.tensor([12.0, -4.0, 0.0])
        moved = transform_state(math.layout, state, yaw, translation)
        reference = state[:, None].expand(-1, 10, -1)
        moved_reference = moved[:, None].expand(-1, 10, -1)
        torch.testing.assert_close(math.features(state), math.features(moved))
        torch.testing.assert_close(math.goal(state, reference), math.goal(moved, moved_reference))
        torch.testing.assert_close(
            math.observation(state, seed["context"], state), math.observation(moved, seed["context"], moved)
        )
        # Moving just the robot (reference unchanged) must not reveal root position to actor.
        shifted = transform_state(math.layout, state, torch.tensor([0.0, 0.0, 0.0, 1.0]), translation)
        torch.testing.assert_close(
            math.observation(state, seed["context"], state), math.observation(shifted, seed["context"], state)
        )
        model = WorldModel(math, self.cfg)
        torch.nn.init.normal_(model.dynamics[-1].weight, std=0.01)
        action = torch.randn(2, 29)
        actual = model(moved, action, seed["context"])
        expected = transform_state(math.layout, model(state, action, seed["context"]), yaw, translation)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_local_delta_reconstructs_target(self):
        math, seed = self.math, self.seed
        target = seed["state"] + 0.1 * torch.randn_like(seed["state"])
        root = math.layout.unpack(target)[2]
        root[:, 3:7] = quat_exp(torch.randn(2, 3))
        # Inject exact increments through output normalization, one sample at a time.
        model = WorldModel(math, self.cfg)
        for i in range(2):
            model.output_norm.mean.copy_(model.target_delta(seed["state"][i], target[i]))
            action = math.layout.unpack(target[i])[3]
            actual = model(seed["state"][i], action, seed["context"][i])
            torch.testing.assert_close(actual, target[i], atol=1e-6, rtol=1e-5)

    def test_analytic_continuation_tracks_hard_threshold_and_has_gradient(self):
        state = self.seed["state"].clone()
        root = self.math.layout.unpack(state)[2]
        root[0, 2] += 0.24
        root[1, 2] += 0.26
        state.requires_grad_()
        probability = self.math.continuation(state, self.seed["state"])
        self.assertGreater(probability[0], 0.5)
        self.assertLess(probability[1], 0.5)
        torch.testing.assert_close(self.math.terminated(state, self.seed["state"]), torch.tensor([False, True]))
        probability.sum().backward()
        self.assertTrue(torch.isfinite(state.grad).all())
        self.assertTrue((state.grad[:, 60] < 0).all())

    def test_replay_preserves_logged_history_without_reconstructing_it(self):
        replay = ReplayBuffer(12, 2)
        for t in range(10):
            replay.append(**transition(self.seed["state"], self.seed["context"], t))
        bytes_per_transition = sum(t.element_size() * t[0, 0].numel() for t in replay.data.values())
        self.assertEqual(bytes_per_transition, 1078)
        for sample in (replay.windows(2, 2, "cpu"), replay.seeds(2, 10, "cpu")):
            torch.testing.assert_close(sample["next_state"][..., -29:], torch.zeros_like(sample["action"]))

    def test_zero_world_delta_preserves_physical_state(self):
        state = self.seed["state"].clone()
        state[:, 29:58] = 0.5
        state[:, 65:68] = torch.tensor([1.0, -0.5, 0.0])
        state[:, 68:71] = torch.tensor([0.0, 0.0, 1.0])
        model = WorldModel(self.math, self.cfg)
        predicted = model(state, torch.zeros(2, 29), self.seed["context"])
        q, dq, root, _ = self.math.layout.unpack(predicted)
        torch.testing.assert_close(q, state[:, :29])
        torch.testing.assert_close(dq, state[:, 29:58])
        torch.testing.assert_close(root, state[:, 58:71])

    def test_world_loss_uses_output_std_and_time_sum(self):
        algorithm = SuperMimic(self.math, self.cfg)
        item = transition(self.seed["state"], self.seed["context"])
        item["next_state"][:, 58] += 0.05  # one root-position error scale
        batch = {key: value[:, None].expand(-1, 2, *value.shape[1:]).clone() for key, value in item.items()}
        batch["valid"] = torch.ones(2, 2, dtype=torch.bool)
        first = algorithm.world_loss(batch)[0]
        algorithm.world.output_norm.var.fill_(100.0)
        second = algorithm.world_loss(batch)[0]
        torch.testing.assert_close(first, torch.tensor(2 * 0.05**2 / self.math.layout.delta_dim))
        torch.testing.assert_close(second, first / 100)
        algorithm.world.output_norm.var.zero_()
        floored = algorithm.world_loss(batch)[0]
        torch.testing.assert_close(floored, torch.tensor(2 * (0.05 / 0.003) ** 2 / self.math.layout.delta_dim))

    def test_compiled_outputs_and_gradients_match_eager_cpu_bf16_fallback(self):
        eager = SuperMimic(self.math, self.cfg)
        torch.nn.init.normal_(eager.world.dynamics[-1].weight, std=0.01)
        compiled = SuperMimic(
            self.math, replace(self.cfg, compile_kernels=True, compile_backend="aot_eager", amp_dtype="bf16")
        )
        compiled.load_state_dict(eager.state_dict())
        outputs, gradients = [], []
        for algorithm in (eager, compiled):
            torch.manual_seed(123)
            with frozen(algorithm.world, algorithm.critic):
                loss, _ = algorithm.imagine(self.seed, self.bank)
                loss.backward()
            outputs.append(loss.detach())
            gradients.append(torch.cat([p.grad.flatten() for p in algorithm.actor.parameters()]))
        torch.testing.assert_close(outputs[0], outputs[1])
        torch.testing.assert_close(gradients[0], gradients[1], atol=2e-6, rtol=2e-4)
        self.assertGreater(gradients[0].norm(), 0)
        replay = ReplayBuffer(4, 2)
        for t in range(3):
            replay.append(**transition(self.seed["state"], self.seed["context"], t))
        batch = replay.windows(2, 2, "cpu")
        torch.testing.assert_close(eager._world_loss(batch)[0], compiled._world_loss(batch)[0])

    def test_runner_warmup_and_resume_refill_without_any_updates(self):
        for resumed in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                runner = object.__new__(SuperMimicRunner)
                runner.math = self.math
                runner.cfg = replace(self.cfg, world_only_iterations=2, max_iterations=3)
                runner.iteration, runner.sim_steps = (2 if resumed else 0), 0
                runner.env = SimpleNamespace(num_envs=2)
                runner.directory = Path(directory)
                runner.replay, runner.bank = [], self.bank
                runner.collect, runner.save, runner.export = Mock(return_value=0), Mock(), Mock()
                runner.algorithm = SimpleNamespace(
                    set_iteration=Mock(return_value=2e-4),
                    fit_world=Mock(return_value={"world_loss": 0}),
                    improve_policy=Mock(return_value={"actor_loss": 0}),
                )
                runner.learn()
                self.assertEqual(runner.collect.call_args_list[0].args, (64,))
                self.assertEqual(runner.algorithm.fit_world.call_count, 1 if resumed else 3)
                self.assertEqual(runner.algorithm.improve_policy.call_count, 1)

    def test_checkpoint_v1_rejected_before_loading_weights(self):
        with self.assertRaisesRegex(ValueError, "v1 weights cannot be reused"):
            validate_checkpoint({"format_version": 1})

    def test_actual_retarget_v2_uses_link_velocity(self):
        path = Path(__file__).resolve().parents[1] / "example/a3/CGC_Sideways_Posture_00122.npz"
        fk = self.math.kinematics
        modes = motion_velocity_modes([path])
        self.assertEqual(modes, ["link"])
        with np.load(path, allow_pickle=False) as source:
            arrays, order = load_motion_arrays(source, list(range(14)), fk.joint_names, fk.body_names)
            arrays["body_quat_w"], _ = as_xyzw_quats(arrays["body_quat_w"], order)
        tensors = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in arrays.items()}
        length = len(tensors["joint_pos"])
        bank = ReferenceBank(tensors, torch.tensor([0, length]), torch.tensor([length]), self.math.layout, fk, modes)
        refs, _ = bank.frames(torch.tensor([0]), torch.tensor([0]), length)
        q, dq, root, _ = self.math.layout.unpack(refs[0])
        torch.testing.assert_close(root[:, 7:10], tensors["body_lin_vel_w"][:, 0])
        finite_difference = (root[2:, :3] - root[:-2, :3]) * 25
        torch.testing.assert_close(root[1:-1, 7:10], finite_difference, atol=3e-7, rtol=1e-5)
        bodies = fk(root, q, dq)
        self.assertLess((bodies[..., :3] - tensors["body_pos_w"]).abs().max(), 0.002)

    def test_mixed_link_and_com_reference_reset_writes_correct_com_velocity(self):
        tensors = {k: torch.cat((v[:3], v[:3]), 0) for k, v in self.bank.tensors.items()}
        tensors["body_ang_vel_w"][:, 0, 1] = 1.0
        tensors["body_lin_vel_w"][:, 0, 0] = 0.5
        bank = ReferenceBank(
            tensors,
            torch.tensor([0, 3, 6]),
            torch.tensor([3, 3]),
            self.math.layout,
            self.math.kinematics,
            ["link", "com"],
        )
        ids = torch.tensor([0, 1])
        frames = torch.zeros(2, dtype=torch.long)
        refs, _ = bank.frames(ids, frames, 1)
        _, _, root, _ = self.math.layout.unpack(refs[:, 0])
        self.assertNotEqual(root[0, 7].item(), root[1, 7].item())
        command = object.__new__(mdp.SuperMimicMotionCommand)
        command.cfg = SimpleNamespace(play_mode=True, reset_hard_limits=True)
        command.reference_bank, command.motion_indices, command.time_steps = bank, ids, frames
        command._env_origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, 3.0, 0.0]])
        command.robot = SimpleNamespace(
            data=SimpleNamespace(joint_pos_limits=torch.tensor([-2.0, 2.0]).expand(2, 29, 2)),
            write_joint_state_to_sim=Mock(),
            write_root_state_to_sim=Mock(),
        )
        with patch.object(command, "_refresh_motion_cache"):
            command._resample_normal_command(ids)
        actual = command.robot.write_root_state_to_sim.call_args.args[0]
        expected = bank.kinematics.root_to_com(root)
        expected[:, :3] += command._env_origins
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual[1, 7:10], tensors["body_lin_vel_w"][3, 0])
        torch.testing.assert_close(bank.kinematics.root_from_com(actual)[..., 7:], root[..., 7:])

    def test_training_reset_noise_and_hard_limits(self):
        command = object.__new__(mdp.SuperMimicMotionCommand)
        command.cfg = A3USuperMimicEnvCfg().commands.motion
        command.reference_bank = self.bank
        command.motion_indices = torch.zeros(2, dtype=torch.long)
        command.time_steps = torch.zeros(2, dtype=torch.long)
        command._env_origins = torch.zeros(2, 3)
        command._env = object()
        command.robot = SimpleNamespace(
            data=SimpleNamespace(joint_pos_limits=torch.tensor([-2.0, 2.0]).expand(2, 29, 2)),
            write_joint_state_to_sim=Mock(),
            write_root_state_to_sim=Mock(),
        )
        ids = torch.arange(2)
        original = self.bank.frames(ids * 0, ids * 0, 1)[0].clone()
        with patch.object(command, "_refresh_motion_cache"), patch.object(mdp, "reset_calibration") as calibration:
            command._resample_normal_command(ids)
        calibration.assert_called_once_with(command._env, ids)
        q, dq = command.robot.write_joint_state_to_sim.call_args.args
        self.assertTrue((q.abs() <= 0.1).all())
        self.assertGreater(q.abs().sum(), 0)
        torch.testing.assert_close(dq, torch.zeros_like(dq))
        root = self.math.kinematics.root_from_com(command.robot.write_root_state_to_sim.call_args.args[0])
        self.assertTrue((root[:, :2].abs() <= 0.05).all())
        self.assertTrue(((root[:, 2] - 1).abs() <= 0.01).all())
        torch.testing.assert_close(self.bank.frames(ids * 0, ids * 0, 1)[0], original)

    def test_policy_seed_filter_requires_full_horizon(self):
        algorithm = SuperMimic(self.math, self.cfg)
        sample = {key: value.repeat_interleave(2, 0) for key, value in self.seed.items()}
        sample["frame"] = torch.tensor([59, 56, 58, 57])
        replay = SimpleNamespace(seeds=Mock(return_value=sample))
        selected = algorithm.sample_valid_starts(replay, self.bank)
        torch.testing.assert_close(selected["frame"], torch.tensor([56, 56]))
        with self.assertRaisesRegex(ValueError, "full imagination horizon"):
            algorithm.sample_valid_starts(replay, SimpleNamespace(lengths=torch.tensor([3])))

    def test_old_algorithm_cannot_silently_start_new_training(self):
        with self.assertRaisesRegex(ValueError, "revision 4"):
            SuperMimic(self.math, replace(self.cfg, algorithm_revision=3))
        with self.assertRaisesRegex(ValueError, "direct-delta"):
            SuperMimic(self.math, replace(self.cfg, explicit_integration=True))

    def test_velocity_metadata_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "motion.npz"
            np.savez(file, body_velocity_reference="link")
            self.assertEqual(motion_velocity_modes([file]), ["link"])
            self.assertEqual(motion_velocity_modes([file], "com"), ["com"])
            np.savez(file, body_velocity_reference="unknown")
            with self.assertRaises(ValueError):
                motion_velocity_modes([file])


class EvaluationTest(unittest.TestCase):
    def test_newton_ground_update_preserves_robot_materials(self):
        import warp as wp
        from newton import ModelFlags

        mu = torch.tensor([1.0, 0.4, 1.1, 1.0])
        model = SimpleNamespace(
            shape_material_mu=wp.from_torch(mu),
            shape_body=wp.from_torch(torch.tensor([-1, 0, 1, -1], dtype=torch.int32)),
        )
        manager = SimpleNamespace(get_model=lambda: model, add_model_change=Mock())
        mdp.set_newton_ground_friction(manager, 0.3)
        torch.testing.assert_close(mu, torch.tensor([0.3, 0.4, 1.1, 0.3]))
        torch.testing.assert_close(torch.maximum(mu[:1], mu[1:3]), mu[1:3])
        manager.add_model_change.assert_called_once_with(ModelFlags.SHAPE_PROPERTIES)

    def test_eval_config_and_fixed_reset_selection(self):
        cfg = A3USuperMimicEnvCfg()
        cfg.evaluation_mode()
        self.assertIsNone(cfg.terminations.time_out)
        self.assertIsNone(cfg.events.calibration_com)
        self.assertEqual(cfg.events.friction.params["dynamic_friction_range"], (1, 1))
        self.assertIsNotNone(A3USuperMimicEnvCfg().terminations.time_out)
        command = object.__new__(mdp.SuperMimicMotionCommand)
        command.cfg, command._env = cfg.commands.motion, SimpleNamespace(device="cpu")
        command.motion_indices, command.time_steps = torch.tensor([0, 0]), torch.tensor([22, 66])
        command.evaluation_motion_ids = torch.tensor([3, 7])
        command.start_time_steps = torch.zeros(2, dtype=torch.long)
        command._episode_start_frames = torch.zeros(2, dtype=torch.long)
        command.fresh_reset = torch.zeros(2, dtype=torch.bool)
        with patch.object(command, "_resample_normal_command"):
            command._resample_command(torch.tensor([0, 1]))
        torch.testing.assert_close(command.motion_indices, torch.tensor([3, 7]))
        torch.testing.assert_close(command.time_steps, torch.zeros(2, dtype=torch.long))

    def test_full_clip_failure_and_padded_batch(self):
        math, cfg, _, seed = fixture()
        # A fake env obeys same-step auto-reset and has a clip longer than 10 sec.
        lengths = torch.tensor([3, 603, 5])
        command = SimpleNamespace(
            cfg=SimpleNamespace(evaluation=True, play_mode=True),
            num_motions=3,
            motion_lengths=lengths,
            motion_files=["short", "long", "fall"],
            evaluation_motion_ids=torch.zeros(2, dtype=torch.long),
            motion_indices=torch.zeros(2, dtype=torch.long),
            time_steps=torch.zeros(2, dtype=torch.long),
        )
        obs = dict(state=seed["state"], context=seed["context"])

        def frames(ids, frame, count):
            return seed["state"][:, None].expand(-1, count, -1), torch.ones(2, count, dtype=torch.bool)

        def reset():
            command.motion_indices.copy_(command.evaluation_motion_ids)
            command.time_steps.zero_()
            return obs, {}

        def step(action):
            failed = (command.motion_indices == 2) & (command.time_steps == 1)
            done = command.time_steps + 1 == lengths[command.motion_indices] - 1
            env.supermimic_transition = dict(
                motion=command.motion_indices.clone(),
                frame=command.time_steps.clone(),
                reward=torch.full((2,), 0.1),
                terminated=failed,
                truncated=done,
            )
            command.time_steps += 1
            command.time_steps[failed | done] = 0
            return obs, torch.full((2,), 0.1), failed, done, {}

        command.reference_bank = SimpleNamespace(frames=frames)
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda _: command),
            num_envs=2,
            device="cpu",
            supermimic_math=math,
            step_dt=0.02,
            reset=reset,
            step=step,
        )
        actor = Mock(side_effect=lambda history, goal: torch.zeros(2, 29))
        rows = evaluate_clips(env, actor, cfg)
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["steps"] for row in rows], [2, 602, 2])
        self.assertEqual([row["completed"] for row in rows], [True, True, False])
        self.assertEqual(rows[2]["failure_frame"], 2)
        self.assertAlmostEqual(rows[2]["normalized_return"], 0.5)
        self.assertEqual(rows, evaluate_clips(env, actor, cfg, bucket_by_length=True))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "eval.json"
            summary = write_report(rows, output, checkpoint="synthetic.pt", seed=42)
            self.assertAlmostEqual(summary["success_rate"], 2 / 3)
            self.assertTrue(output.with_suffix(".csv").exists())

    def test_early_truncation_is_an_error(self):
        tracker = ClipResults([0], [1000], ["long"], 0.02)
        with self.assertRaisesRegex(RuntimeError, "Unexpected evaluation truncation"):
            tracker.update(
                dict(
                    motion=torch.tensor([0]),
                    frame=torch.tensor([0]),
                    reward=torch.tensor([0.1]),
                    terminated=torch.tensor([False]),
                    truncated=torch.tensor([True]),
                )
            )
        tracker = ClipResults([0], [1000], ["long"], 0.02)
        with self.assertRaises(FloatingPointError):
            tracker.update(
                dict(
                    motion=torch.tensor([0]),
                    frame=torch.tensor([0]),
                    reward=torch.tensor([float("nan")]),
                    terminated=torch.tensor([False]),
                    truncated=torch.tensor([False]),
                )
            )


class TrainingMetricsTest(unittest.TestCase):
    def test_tracking_diagnostics_distinguish_global_drift_and_relative_tracking(self):
        math, _, _, seed = fixture()
        reference = seed["state"]
        q, dq, root, previous = math.layout.unpack(reference)
        root = root.clone()
        root[:, 0] += 1.0
        moved = math.layout.pack(q, dq, root, previous)
        diagnostics = {}
        expected = math.reward_terms(reference, previous, moved, reference, seed["context"])
        actual = math.reward_terms(reference, previous, moved, reference, seed["context"], diagnostics=diagnostics)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
        torch.testing.assert_close(diagnostics["error_anchor_pos"], torch.ones(2))
        torch.testing.assert_close(diagnostics["error_body_pos_global"], torch.ones(2))
        torch.testing.assert_close(diagnostics["error_body_pos"], torch.zeros(2), atol=1e-7, rtol=0)
        torch.testing.assert_close(diagnostics["mpjpe"], diagnostics["error_body_pos"] * 1000)
        self.assertTrue(all(torch.isfinite(value).all() for value in diagnostics.values()))

    def test_episode_metrics_include_terminal_errors_and_overlapping_reasons(self):
        stats = EpisodeStatistics(2, "cpu", window=2)
        false = torch.tensor([False, False])
        first, second = torch.tensor([True, False]), torch.tensor([False, True])
        for step in range(3):
            terminated = first if step == 1 else false
            truncated = first if step == 1 else second if step == 2 else false
            stats.update(
                torch.tensor([0.1, 0.05]),
                terminated,
                truncated,
                {},
                {"error_body_pos": torch.tensor([step + 1.0, (step + 1.0) * 10])},
                {"fallen": terminated, "time_out": truncated},
                remaining_steps=torch.tensor([[4, 3], [3, 2], [4, 1]][step]),
            )
        m = stats.metrics()
        self.assertAlmostEqual(m["motion/ep_error_body_pos"], (1.5 + 20) / 2)
        self.assertAlmostEqual(m["episode_normalized_return"], 0.5)
        self.assertEqual(m["termination/fallen"], 0.5)
        self.assertEqual(m["termination/time_out"], 1.0)  # flags are not mutually exclusive
        self.assertNotIn("termination/foot_body_pos", m)
        torch.testing.assert_close(stats.tracking_sums["ep_error_body_pos"], torch.tensor([3.0, 0.0]))

    def test_sampler_diagnostics_use_actual_probabilities_and_only_visited_returns(self):
        sampler = ReturnSampler(torch.tensor([51, 51]), 50.0)
        self.assertAlmostEqual(sampler.metrics()["sampling_entropy"], 1.0)
        self.assertNotIn("sampling_return_mean", sampler.metrics())
        sampler.update(torch.tensor([0]), torch.tensor([0.2]))
        m, p = sampler.metrics(), sampler.probabilities()
        expected = -(p * p.log()).sum() / np.log(2)
        self.assertAlmostEqual(m["sampling_entropy"], expected.item())
        self.assertAlmostEqual(m["sampling_return_mean"], 0.04)
        self.assertEqual(m["sampling_visited_fraction"], 0.5)
        self.assertAlmostEqual(m["sampling_top1_prob"], p.max().item())
        single = ReturnSampler(torch.tensor([2]), 50.0).metrics()
        self.assertEqual(single["sampling_entropy"], 0.0)
        self.assertEqual(single["motion_sampling_prob_entropy"], 0.0)

    def test_episode_return_includes_terminal_step_and_spans_collection_calls(self):
        stats = EpisodeStatistics(2, "cpu", window=2)
        false = torch.zeros(2, dtype=torch.bool)
        stats.update(
            torch.tensor([1.0, 10.0]),
            false,
            false,
            {"motion_body_pos": torch.tensor([1.0, 10.0])},
            remaining_steps=torch.tensor([8, 3]),
        )
        self.assertEqual(stats.metrics(), {})  # unfinished trajectories are never logged as zero
        stats.update(
            torch.tensor([2.0, 20.0]),
            torch.tensor([True, False]),
            false,
            {"motion_body_pos": torch.tensor([2.0, 20.0])},
            remaining_steps=torch.tensor([7, 2]),
        )
        self.assertEqual(stats.metrics()["mean_reward"], 3.0)
        self.assertEqual(stats.metrics()["mean_episode_length"], 2.0)
        stats.update(
            torch.tensor([4.0, 30.0]),
            false,
            torch.tensor([False, True]),
            {"motion_body_pos": torch.tensor([4.0, 30.0])},
            remaining_steps=torch.tensor([8, 1]),
        )
        metrics = stats.metrics()
        self.assertEqual(metrics["mean_reward"], 31.5)  # (3 + 60) / 2
        self.assertEqual(metrics["mean_episode_length"], 2.5)
        self.assertEqual(metrics["episode_failure_rate"], 0.5)
        self.assertEqual(metrics["episode_reward/motion_body_pos"], 31.5)
        torch.testing.assert_close(stats.returns, torch.tensor([4.0, 0.0]))

    def test_standard_action_term_preserves_executed_action_history(self):
        from isaaclab.envs.mdp.actions import JointPositionAction

        term = object.__new__(JointPositionAction)
        term._raw_actions = torch.zeros(2, 29)
        term._scale, term._offset = 0.5, 0.2
        term.cfg = SimpleNamespace(clip=None)
        action = torch.full((2, 29), 0.3)
        executed = action + 0.1
        term.process_actions(executed)
        torch.testing.assert_close(term.raw_actions, executed)
        torch.testing.assert_close(term.processed_actions, torch.full_like(action, 0.4))
        term.reset(torch.tensor([0]))
        self.assertEqual(term.raw_actions[0].count_nonzero(), 0)
        term.process_actions(action)
        torch.testing.assert_close(term.processed_actions, action * 0.5 + 0.2)

    def test_tensorboard_logs_episode_return_and_separate_step_reward(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        math, cfg, _, _ = fixture()
        with tempfile.TemporaryDirectory() as directory:
            runner = object.__new__(SuperMimicRunner)
            runner.math = math
            runner.directory, runner.cfg, runner.iteration = Path(directory), cfg, 5
            runner.env = SimpleNamespace()
            runner.writer = runner.make_writer()
            metrics = dict(phase="policy", mean_step_reward=0.08, world_loss=0.02, env_steps_per_s=100)
            runner.log_metrics(metrics)
            runner.iteration = 6
            runner.log_metrics(
                dict(
                    metrics,
                    mean_reward=40.0,
                    mean_episode_length=500.0,
                    **{
                        "motion/error_body_pos": 0.12,
                        "motion/sampling_short_tail_prob": 0.0,
                        "motion/sampling_remaining_steps_mean": 150.0,
                        "motion/sampling_eligible_bin_fraction": 0.9,
                        "termination/root_height": 0.25,
                        "imagination_reward/motion_body_pos": 0.015,
                    },
                )
            )
            runner.writer.close()
            events = EventAccumulator(directory).Reload()
            rewards = events.Scalars("Train/mean_reward")
            self.assertEqual([(event.step, event.value) for event in rewards], [(6, 40.0)])
            self.assertEqual(len(events.Scalars("Train/mean_step_reward")), 2)
            self.assertAlmostEqual(events.Scalars("Metrics/motion/error_body_pos")[0].value, 0.12)
            self.assertEqual(events.Scalars("Metrics/motion/sampling_short_tail_prob")[0].value, 0.0)
            self.assertEqual(events.Scalars("Metrics/motion/sampling_remaining_steps_mean")[0].value, 150.0)
            self.assertAlmostEqual(events.Scalars("Metrics/motion/sampling_eligible_bin_fraction")[0].value, 0.9)
            self.assertEqual(events.Scalars("Episode_Termination/root_height")[0].value, 0.25)
            self.assertAlmostEqual(events.Scalars("Imagination_Reward/motion_body_pos")[0].value, 0.015)
            self.assertNotIn("Episode_Termination/foot_body_pos", events.Tags()["scalars"])


if __name__ == "__main__":
    unittest.main()
