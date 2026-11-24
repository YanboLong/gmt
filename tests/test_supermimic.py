r"""用途：
Math and integration-contract tests; optional CUDA replay check, no simulator or training job.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import torch
from whole_body_tracking.robots.a3u import JOINT_ORDER
from whole_body_tracking.supermimic.learning.algorithm import SuperMimic, lambda_returns
from whole_body_tracking.supermimic.learning.config import SuperMimicCfg
from whole_body_tracking.supermimic.learning.models import frozen
from whole_body_tracking.supermimic.mdp.reference import ReferenceBank
from whole_body_tracking.supermimic.learning.replay import ReplayBuffer
from whole_body_tracking.supermimic.runner import PolicyHistory, SuperMimicRunner, validate_contract
from whole_body_tracking.supermimic.learning.sampling import ReturnSampler
from whole_body_tracking.supermimic.mdp.state import StateLayout, TrackingMath
from whole_body_tracking.tasks.supermimic import mdp
from whole_body_tracking.tasks.supermimic.env import SuperMimicEnv
from whole_body_tracking.tasks.supermimic.env_cfg import A3USuperMimicEnvCfg
from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import BODY_NAMES, A3UFlatEnvCfg
from whole_body_tracking.utils.helpers import as_xyzw_quats
from whole_body_tracking.utils.motion_data import load_motion_arrays


def fixture(n=2, length=60):
    layout = StateLayout()
    math = TrackingMath(layout, torch.zeros(29), torch.full((29,), -2.0), torch.full((29,), 2.0))
    bodies = torch.zeros(n, 14, 13)
    bodies[..., 2], bodies[..., 6] = 1.0, 1.0
    state = layout.pack(torch.zeros(n, 29), torch.zeros(n, 29), bodies[:, 0], torch.zeros(n, 29))
    context = torch.zeros(n, 33)
    context[:, 0] = 0.7
    tensors = dict(
        joint_pos=torch.zeros(length, 29),
        joint_vel=torch.zeros(length, 29),
        body_pos_w=bodies[:1, :, :3].expand(length, -1, -1).clone(),
        body_quat_w=bodies[:1, :, 3:7].expand(length, -1, -1).clone(),
        body_lin_vel_w=torch.zeros(length, 14, 3),
        body_ang_vel_w=torch.zeros(length, 14, 3),
    )
    bank = ReferenceBank(tensors, torch.tensor([0, length]), torch.tensor([length]), layout)
    cfg = SuperMimicCfg(
        compile_kernels=False,
        amp_dtype="none",
        world_hidden=(32, 32),
        encoder_hidden=(32,),
        decoder_hidden=(32,),
        critic_hidden=(32,),
        horizon=3,
        world_window=2,
        world_batch_size=2,
        imagination_batch_size=2,
        world_batches=1,
        critic_epochs=1,
        critic_minibatches=2,
    )
    seed = dict(
        state=state,
        context=context,
        motion=torch.zeros(n, dtype=torch.long),
        frame=torch.zeros(n, dtype=torch.long),
        history=math.observation(state, context, state)[:, None].expand(-1, 10, -1).clone(),
    )
    return math, cfg, bank, seed


def transition(state, context, value=0, done=False):
    n = len(state)
    return dict(
        state=state.clone(),
        next_state=state.clone(),
        context=context.clone(),
        action=torch.full((n, 29), float(value)),
        reward=torch.ones(n),
        terminated=torch.full((n,), done),
        truncated=torch.zeros(n, dtype=torch.bool),
        motion=torch.zeros(n, dtype=torch.long),
        frame=torch.full((n,), value, dtype=torch.long),
    )


class MathTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.math, self.cfg, self.bank, self.seed = fixture()

    def test_paper_dimensions_and_perfect_reward(self):
        m, s = self.math, self.seed["state"]
        self.assertEqual(s.shape[-1], 100)
        self.assertEqual(m.observation(s, self.seed["context"], s).shape[-1], 99)
        self.assertEqual(m.goal(s, s[:, None].expand(-1, 10, -1)).shape[-1], 730)
        torch.testing.assert_close(m.reward(s, torch.zeros(2, 29), s, s), torch.full((2,), 0.1))
        self.assertFalse(m.terminated(s, s).any())

    def test_action_smoothness_and_limits(self):
        m, s = self.math, self.seed["state"]
        action = torch.ones(2, 29)
        torch.testing.assert_close(m.reward(s, action, s, s), torch.full((2,), (5.0 - 2.9) * 0.02))
        limited = s.clone()
        limited[:, 0] = 2.5
        torch.testing.assert_close(m.reward(s, torch.zeros_like(action), limited, limited), torch.full((2,), 0.08))

    def test_root_termination_thresholds_without_end_effector_failure(self):
        m, s = self.math, self.seed["state"]
        ref = s.clone()
        _, _, body, _ = m.layout.unpack(ref)
        ref[:, 0] += 0.5  # a joint/end-effector change alone does not terminate
        self.assertFalse(m.terminated(s, ref).any())
        body[:, 2] += 0.251
        self.assertTrue(m.terminated(s, ref).all())
        ref = s.clone()
        _, _, body, _ = m.layout.unpack(ref)
        body[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        self.assertTrue(m.terminated(s, ref).all())

    def test_quaternion_sign_and_exact_match_gradients(self):
        m, s = self.math, self.seed["state"]
        opposite = s.clone()
        _, _, body, _ = m.layout.unpack(opposite)
        body[..., 3:7] *= -1
        self.assertEqual(m.state_error(s, opposite).sum(), 0)
        predicted = s.clone().requires_grad_()
        reward = m.reward(s, torch.zeros(2, 29), predicted, opposite)
        reward.sum().backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())

    def test_goal_invariant_to_environment_xy_origin(self):
        m, s = self.math, self.seed["state"]
        moved = s.clone()
        _, _, body, _ = m.layout.unpack(moved)
        body[..., :2] += torch.tensor([100.0, -75.0])
        torch.testing.assert_close(m.goal(s, s[:, None]), m.goal(moved, moved[:, None]))
        torch.testing.assert_close(m.features(s), m.features(moved))

    def test_context_offsets_and_sensor_noise(self):
        m, s, c = self.math, self.seed["state"], self.seed["context"]
        c[:, 1:30] = 0.01
        obs = m.observation(s, c, s)
        torch.testing.assert_close(obs[:, :29], torch.full((2, 29), -0.01))
        noisy = m.noisy_observation(s, c, s)
        self.assertTrue(((noisy - obs).abs() <= m.obs_noise + 1e-7).all())
        torch.testing.assert_close(noisy[:, 64:93], obs[:, 64:93])

    def test_lambda_return_stops_only_on_given_survival(self):
        reward = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        cont = torch.tensor([[0.0, 1.0], [1.0, 1.0]])
        values = torch.tensor([[0.0, 0.0], [4.0, 4.0], [6.0, 6.0]], requires_grad=True)
        targets = lambda_returns(reward, cont, values, 0.9, 0.95)
        torch.testing.assert_close(targets[1], torch.full((2,), 7.4))
        self.assertEqual(targets[0, 0], 1)
        self.assertAlmostEqual(targets[0, 1].item(), 1 + 0.9 * (0.05 * 4 + 0.95 * 7.4), places=5)
        self.assertFalse(targets.requires_grad)

    def test_bptt_freezes_weights_not_inputs(self):
        alg = SuperMimic(self.math, self.cfg)
        with frozen(alg.world, alg.critic):
            loss, data = alg.imagine(self.seed, self.bank)
            loss.backward()
        grads = [p.grad for p in alg.actor.parameters()]
        self.assertGreater(sum(g.abs().sum() for g in grads if g is not None), 0)
        self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads))
        self.assertTrue(all(p.grad is None for p in alg.world.parameters()))
        self.assertTrue(all(p.grad is None for p in alg.critic.parameters()))
        self.assertTrue(all(p.requires_grad for p in alg.world.parameters()))
        self.assertTrue(all(not value.requires_grad for value in data["critic_inputs"]))
        self.assertFalse(alg.critic_batch(data["critic_inputs"]).requires_grad)

    def test_terminal_critic_keeps_actor_gradient(self):
        alg = SuperMimic(self.math, self.cfg)
        # A zero-initialized dynamics head has zero da->ds Jacobian until fitted.
        torch.nn.init.normal_(alg.world.dynamics[-1].weight, std=0.01)
        # With rewards removed, the ONLY actor signal is the differentiable terminal value.
        with (
            patch.object(
                alg, "_reward_terms", side_effect=lambda *args: {"test": args[0].new_zeros(args[0].shape[:-1])}
            ),
            frozen(alg.world, alg.critic),
        ):
            loss, _ = alg.imagine(self.seed, self.bank)
            loss.backward()
        self.assertGreater(sum(p.grad.abs().sum() for p in alg.actor.parameters() if p.grad is not None), 0)

    def test_autoregressive_world_loss_ignores_post_reset_tail(self):
        alg = SuperMimic(self.math, self.cfg)
        replay = ReplayBuffer(8, 2)
        for t in range(2):
            replay.append(**transition(self.seed["state"], self.seed["context"], t, done=(t == 0)))
        batch = replay.windows(2, 2, "cpu")
        ref = self.seed["state"][:, None].expand(-1, 2, -1)
        original = alg.world_loss(batch, ref)[0]
        batch["next_state"][:, 1, :29] += 100
        changed = alg.world_loss(batch, ref)[0]
        torch.testing.assert_close(original, changed)
        changed.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in alg.world.parameters()))

    def test_phase_wiring_without_optimizer_updates(self):
        alg = SuperMimic(self.math, self.cfg)
        replay = ReplayBuffer(12, 2)
        for t in range(10):
            replay.append(**transition(self.seed["state"], self.seed["context"], t))
        original = [p.detach().clone() for p in alg.actor.parameters()]
        # Exercise both complete phase interfaces, but never take a training step.
        with patch.object(alg, "_step", return_value=torch.tensor(0.0)) as optimizer_step:
            world = alg.fit_world(replay, self.bank)
            policy = alg.improve_policy(replay, self.bank)
        self.assertEqual(optimizer_step.call_count, 4)  # 1 world, 1 actor, 2 critic minibatches
        self.assertTrue(all(np.isfinite(value) for value in (world | policy).values()))
        for before, after in zip(original, alg.actor.parameters(), strict=True):
            torch.testing.assert_close(before, after)

    def test_clip_boundary_does_not_reward_clamped_future(self):
        alg = SuperMimic(self.math, self.cfg)
        self.seed["frame"].fill_(self.bank.lengths[0] - 2)
        with frozen(alg.world, alg.critic):
            loss, data = alg.imagine(self.seed, self.bank)
        # Exactly one valid transition remains, hence R_0 == r_1, with no V_H bootstrap.
        torch.testing.assert_close(loss, -data["rewards"][0].mean())
        torch.testing.assert_close(data["rewards"][1:], torch.zeros_like(data["rewards"][1:]))


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.math, self.cfg, self.bank, self.seed = fixture()

    def test_executed_action_and_terminal_state_are_copied(self):
        replay = ReplayBuffer(8, 2)
        entry = transition(self.seed["state"], self.seed["context"], 3, True)
        entry["next_state"][:, 0] = 42
        replay.append(**entry)
        entry["next_state"].zero_()
        self.assertTrue((replay.data["next_state"][0, :, 0] == 42).all())
        self.assertTrue((replay.data["action"][0] == 3).all())
        self.assertTrue((replay.episode == 1).all())

    def test_windows_cannot_cross_terminal_or_timeout(self):
        for timeout in (False, True):
            replay = ReplayBuffer(8, 2)
            for t in range(4):
                entry = transition(self.seed["state"], self.seed["context"], t, t == 1 and not timeout)
                entry["truncated"].fill_(t == 1 and timeout)
                replay.append(**entry)
            with patch.object(replay, "_starts", return_value=(torch.zeros(2, dtype=torch.long), torch.tensor([0, 1]))):
                batch = replay.windows(2, 4, "cpu")
            torch.testing.assert_close(batch["valid"], torch.tensor([[True, True, False, False]]).expand(2, -1))
            if timeout:
                self.assertFalse(batch["terminated"].any())

    def test_history_padding_after_reset_and_wraparound(self):
        replay = ReplayBuffer(4, 2)
        for t in range(7):
            entry = transition(self.seed["state"], self.seed["context"], t, t == 4)
            entry["state"][:, 0] = t
            replay.append(**entry)
        with patch.object(replay, "_starts", return_value=(torch.tensor([6, 5]), torch.tensor([0, 1]))):
            result = replay.seeds(2, 4, "cpu")["history_state"][..., 0]
        torch.testing.assert_close(result, torch.tensor([[5.0, 5.0, 5.0, 6.0], [5.0, 5.0, 5.0, 5.0]]))
        with patch.object(replay, "_starts", return_value=(torch.tensor([3]), torch.tensor([0]))):
            batch = replay.windows(1, 4, "cpu")
        torch.testing.assert_close(batch["frame"], torch.tensor([[3, 4, 5, 6]]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA replay test requires a GPU")
    def test_cuda_replay_matches_cpu_after_reset_and_wraparound(self):
        device = torch.device("cuda", torch.cuda.current_device())
        buffers = (ReplayBuffer(4, 2, "cpu"), ReplayBuffer(4, 2, device))
        for t in range(7):
            entry = transition(self.seed["state"], self.seed["context"], t, t == 4)
            entry["state"][:, 0] = t
            for replay in buffers:
                replay.append(**{key: value.to(replay.device) for key, value in entry.items()})
        self.assertEqual(buffers[1].episode.device, device)
        self.assertTrue(all(value.device == device for value in buffers[1].data.values()))
        samples = []
        for replay in buffers:
            with patch.object(
                replay,
                "_starts",
                return_value=(torch.tensor([3], device=replay.device), torch.tensor([0], device=replay.device)),
            ):
                windows = replay.windows(1, 4, replay.device)
            with patch.object(
                replay,
                "_starts",
                return_value=(torch.tensor([6, 5], device=replay.device), torch.tensor([0, 1], device=replay.device)),
            ):
                seeds = replay.seeds(2, 4, replay.device)
            samples.append((windows, seeds))
        for cpu_sample, gpu_sample in zip(*samples, strict=True):
            for key, value in gpu_sample.items():
                self.assertEqual(value.device, device)
                torch.testing.assert_close(value.cpu(), cpu_sample[key])

    def test_nonfinite_replay_rejected_before_mutation(self):
        replay = ReplayBuffer(8, 2)
        entry = transition(self.seed["state"], self.seed["context"])
        entry["next_state"][0, 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            replay.append(**entry)
        self.assertEqual(len(replay), 0)

    def test_live_history_matches_replay_padding(self):
        history = PolicyHistory(self.math, 3, noisy=False)
        state, context = self.seed["state"], self.seed["context"]
        history.push(state, context, state)
        state = state.clone()
        state[:, 0] = 1
        result = history.push(state, context, state, torch.tensor([True, False]))
        torch.testing.assert_close(result[..., 0], torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]))


class IntegrationContractTest(unittest.TestCase):
    def test_independent_task_does_not_mutate_sonic(self):
        sonic = A3UFlatEnvCfg()
        cfg = A3USuperMimicEnvCfg()
        self.assertEqual(
            gym.spec("Tracking-Flat-A3U-SuperMimic-v0").entry_point,
            "whole_body_tracking.tasks.supermimic.env:SuperMimicEnv",
        )
        self.assertEqual(cfg.commands.motion.anchor_body_name, "pelvis_link")
        self.assertEqual(cfg.commands.motion.reset_min_remaining_s, 1.0)
        self.assertEqual(sonic.commands.motion.anchor_body_name, "torso_Link")
        self.assertIsNotNone(sonic.events.push_robot)
        self.assertIsNotNone(sonic.scene.contact_forces)
        self.assertIsNone(cfg.scene.contact_forces)
        self.assertEqual(list(cfg.terminations.to_dict()), ["time_out", "clip_end", "fallen"])
        cfg.play_mode()
        self.assertTrue(cfg.commands.motion.play_mode)
        self.assertEqual(cfg.events.friction.params["dynamic_friction_range"], (1.0, 1.0))
        self.assertEqual(A3USuperMimicEnvCfg().events.friction.params["dynamic_friction_range"], (0.3, 1.2))
        self.assertFalse(A3USuperMimicEnvCfg().commands.motion.play_mode)

    def test_new_command_does_not_skip_first_frame_after_auto_reset(self):
        command = object.__new__(mdp.SuperMimicMotionCommand)
        command._global_sim_step = 0
        command.time_steps = torch.tensor([8, 50])
        command.fresh_reset = torch.tensor([False, True])
        with patch.object(command, "_refresh_motion_cache"):
            command._update_command()
        torch.testing.assert_close(command.time_steps, torch.tensor([9, 50]))

    def test_reward_capture_precedes_auto_reset_and_compensates_dt(self):
        math, _, _, seed = fixture()
        state = seed["state"]
        flag_views = {
            "fallen": torch.tensor([True, False]),
            "clip_end": torch.tensor([False, True]),
            "time_out": torch.tensor([False, False]),
        }
        env = SimpleNamespace(
            supermimic_math=math,
            step_dt=0.02,
            supermimic_transition={"state": state.clone(), "context": seed["context"]},
            action_manager=SimpleNamespace(
                action=torch.zeros(2, 29),
                get_term=lambda _: SimpleNamespace(executed_actions=torch.full((2, 29), 0.1)),
            ),
            termination_manager=SimpleNamespace(
                terminated=torch.tensor([True, False]),
                time_outs=torch.tensor([False, True]),
                active_terms=["fallen", "clip_end", "time_out"],
                get_term=flag_views.__getitem__,
            ),
            command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(record_return=lambda r: None)),
        )
        with (
            patch.object(mdp, "state_observation", return_value=state),
            patch.object(mdp, "next_reference", return_value=state),
        ):
            reward = mdp.capture_reward(env)
        torch.testing.assert_close(reward * 0.02, torch.full((2,), 0.1))
        torch.testing.assert_close(env.supermimic_transition["action"], torch.zeros(2, 29))
        for value in flag_views.values():
            value.zero_()  # automatic reset must not overwrite the captured reason
        state.zero_()  # stand-in for reset mutating simulator views
        self.assertGreater(env.supermimic_transition["next_state"].abs().sum(), 0)
        self.assertTrue(env.supermimic_transition["terminated"][0])
        self.assertFalse(env.supermimic_transition["terminated"][1])
        self.assertEqual(env.supermimic_termination_reasons["clip_end"].tolist(), [False, True])
        self.assertEqual(env.supermimic_tracking_metrics["error_anchor_pos"].tolist(), [0.0, 0.0])

    def test_newton_friction_context_matches_every_shape(self):
        import warp as wp

        values = torch.tensor([[0.4, 0.9, 0.8], [1.1, 0.5, 0.7]])
        notifications = []
        term = object.__new__(mdp.RecordedFriction)
        term._impl = SimpleNamespace(
            _friction_binding=wp.from_torch(values),
            _notify_shape_properties="shape",
            _newton_manager=SimpleNamespace(add_model_change=notifications.append),
        )
        env = SimpleNamespace(num_envs=2, device="cpu", supermimic_context=torch.zeros(2, 33))
        with (
            patch.object(mdp.randomize_rigid_body_material, "__call__"),
            patch.object(mdp, "set_newton_ground_friction") as ground,
        ):
            term(env, None, (0.3, 1.2), (0.3, 1.2), (0, 0), 64, None)
        torch.testing.assert_close(values, torch.tensor([[0.4, 0.4, 0.4], [1.1, 1.1, 1.1]]))
        torch.testing.assert_close(env.supermimic_context[:, 0], values[:, 0])
        self.assertEqual(notifications, ["shape"])
        ground.assert_called_once_with(term._impl._newton_manager, 0.3)

    def test_calibration_com_context_matches_simulator_writes(self):
        math, _, _, _ = fixture()
        com = torch.zeros(2, 1, 7)
        com[..., 6] = 1.0
        writes = []
        robot = SimpleNamespace(
            body_names=["torso_Link"],
            data=SimpleNamespace(default_joint_pos=torch.zeros(2, 29), body_com_pose_b=com),
            set_coms_index=lambda **kwargs: writes.append(kwargs),
        )
        action = SimpleNamespace(_offset=torch.zeros(2, 29))
        env = SimpleNamespace(
            scene={"robot": robot},
            supermimic_math=math,
            num_envs=2,
            device="cpu",
            action_manager=SimpleNamespace(get_term=lambda name: action),
            sim=SimpleNamespace(physics_manager=SimpleNamespace(__name__="NewtonMJWarpManager")),
        )
        mdp.calibration_and_com(env, None)
        torch.testing.assert_close(action._offset, env.supermimic_context[:, 1:30])
        torch.testing.assert_close(robot.data.default_joint_pos, action._offset)
        torch.testing.assert_close(writes[0]["coms"][:, 0], env.supermimic_context[:, -3:])
        self.assertEqual(writes[0]["coms"].shape, (2, 1, 3))
        self.assertTrue((env.supermimic_context[:, 1:30].abs() <= 0.01).all())
        self.assertTrue((env.supermimic_context[:, -3:].abs() <= torch.tensor([0.025, 0.05, 0.05])).all())

    def test_return_sampler_bootstraps_truncation_but_not_failure(self):
        command = object.__new__(mdp.SuperMimicMotionCommand)
        command.cfg = SimpleNamespace(play_mode=False)
        command._env = SimpleNamespace(
            num_envs=2,
            device="cpu",
            step_dt=0.02,
            supermimic_math=SimpleNamespace(max_step_reward=0.1),
            max_episode_length=3,
            termination_manager=SimpleNamespace(terminated=torch.tensor([False, True])),
        )
        command.return_sampler = ReturnSampler(torch.tensor([4, 4]), 50.0)
        command.motion_lengths = torch.tensor([4])
        command.motion_indices = torch.tensor([0, 0])
        command.time_steps = torch.tensor([0, 0])
        command._all_env_ids = torch.tensor([0, 1])
        command.return_lengths = torch.zeros(2, dtype=torch.long)
        command.episode_return = torch.zeros(2)
        command.discounted_return = torch.zeros(2)
        command.failed = torch.zeros(2, dtype=torch.bool)
        command.start_bin = torch.tensor([0, 1])
        for _ in range(3):
            command.record_return(torch.tensor([0.1, 0.1]))
            command.time_steps += 1
        command._flush_returns(torch.tensor([0, 1]))
        torch.testing.assert_close(command.return_sampler.returns, torch.tensor([0.2, 0.2 * (1 - 0.99**3)]))
        torch.testing.assert_close(command.return_lengths, torch.zeros(2, dtype=torch.long))

    def test_reference_named_axes_actual_a3u_npz(self):
        path = Path(__file__).resolve().parents[1] / "example/a3/CGC_Sideways_Posture_00122.npz"
        with np.load(path, allow_pickle=True) as source:
            arrays, order = load_motion_arrays(source, list(range(14)), JOINT_ORDER, BODY_NAMES)
            arrays["body_quat_w"], _ = as_xyzw_quats(arrays["body_quat_w"], order)
        tensors = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in arrays.items()}
        count = tensors["joint_pos"].shape[0]
        bank = ReferenceBank(tensors, torch.tensor([0, count]), torch.tensor([count]), StateLayout())
        ref, valid = bank.frames(torch.tensor([0]), torch.tensor([count - 2]), 10)
        self.assertEqual(ref.shape, (1, 10, 100))
        self.assertEqual(valid.sum(), 2)
        math = fixture()[0]
        self.assertTrue(torch.isfinite(math.goal(ref[:, 0], ref)).all())
        self.assertTrue((math.reward(ref[:, 0], torch.zeros(1, 29), ref[:, 1], ref[:, 1]) <= 5).all())

    def test_return_mixture_prioritizes_low_returns_and_remembers_them(self):
        sampler = ReturnSampler(torch.tensor([101, 51]), 50.0)
        p0 = sampler.probabilities()
        torch.testing.assert_close(p0, torch.ones(3) / 3)
        sampler.update(torch.tensor([0, 1, 2]), torch.tensor([0.0, 1.0, 1.0]))
        p = sampler.probabilities()
        self.assertGreater(p[0], p[1])
        self.assertTrue((p >= 0.5 / 3).all())
        sampler.sample(1)  # Past softmax weights are an EMA updated at resets.
        sampler.returns.fill_(1)
        self.assertGreater(sampler.probabilities()[0], sampler.probabilities()[1])
        motion, frame = sampler.sample(100)
        self.assertTrue((frame < sampler.lengths[motion] - 1).all())

    def test_schedule_and_config_validation(self):
        cfg = SuperMimicCfg()
        self.assertEqual(sum(cfg.collection_steps(i) for i in range(100)), 250)
        self.assertEqual(cfg.lr_factor(0), 1.0)
        self.assertAlmostEqual(cfg.lr_factor(300000), 0.03)
        self.assertEqual(cfg.max_iterations, 320000)
        self.assertEqual(cfg.lr_decay_iterations, 250000)
        self.assertEqual(cfg.replay_device, "gpu")
        for replay_device in ("gpu", "cuda", "cpu"):
            replace(cfg, replay_device=replay_device).validate()
        with self.assertRaises(ValueError):
            replace(cfg, replay_device="invalid").validate()
        self.assertEqual(sum(cfg.collection_steps(i) for i in range(cfg.max_iterations)), 800000)
        self.assertEqual(sum(cfg.collection_steps(i) for i in range(cfg.lr_decay_iterations)), 625000)
        with self.assertRaises(ValueError):
            replace(cfg, replay_steps=4).validate()

    def test_all_supermimic_tasks_default_to_gpu_replay_compile_and_bf16_with_explicit_opt_out(self):
        from whole_body_tracking.supermimic.protocol import TASKS, policy_types

        self.assertEqual(len(TASKS), 5)
        for task in TASKS:
            with self.subTest(task=task):
                cfg_type = policy_types(task)[0]
                cfg = cfg_type()
                cfg.validate()
                self.assertEqual((cfg.replay_device, cfg.compile_kernels, cfg.amp_dtype), ("gpu", True, "bf16"))
                overrides = dict(compile_kernels=False, amp_dtype="none", replay_device="cpu")
                for changed in (cfg_type(**overrides), cfg_type().from_dict(overrides)):
                    changed.validate()
                    self.assertEqual(
                        (changed.replay_device, changed.compile_kernels, changed.amp_dtype), ("cpu", False, "none")
                    )
                parsed_none = cfg_type(compile_kernels=False, amp_dtype=None)
                parsed_none.validate()
                self.assertEqual(parsed_none.to_dict()["amp_dtype"], "none")

    def test_check_cli_applies_overrides_after_variadic_viz(self):
        root = Path(__file__).resolve().parents[1]
        command = [
            sys.executable,
            str(root / "scripts/train.py"),
            "--task",
            "Tracking-Flat-A3U-SuperMimic-v0",
            "--check",
            "--motion_file",
            str(root / "example/a3/CGC_Sideways_Posture_00122.npz"),
            "--num_envs",
            "2",
            "--viz",
            "none",
            "agent.world_batch_size=32",
            "agent.imagination_batch_size=64",
            "agent.replay_device=gpu",
            "agent.compile_kernels=false",
            "agent.amp_dtype=none",
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
        result = json.loads(result.stdout[result.stdout.index("{\n") :])
        self.assertFalse(result["simulation_launched"])
        self.assertEqual(result["agent"]["world_batch_size"], 32)
        self.assertEqual(result["agent"]["imagination_batch_size"], 64)
        self.assertEqual(result["agent"]["replay_device"], "gpu")
        self.assertFalse(result["agent"]["compile_kernels"])
        self.assertEqual(result["agent"]["amp_dtype"], "none")

    def test_check_cli_uses_task_motion_default_in_both_common_entrypoints(self):
        root = Path(__file__).resolve().parents[1]
        for entrypoint, task_args in (
            ("scripts/train.py", ["--task=Tracking-Flat-A3U-SuperMimic-v0"]),
            ("scripts/rsl_rl/train.py", ["--task=Tracking-Flat-A3U-SuperMimic-v0"]),
        ):
            with self.subTest(entrypoint=entrypoint):
                result = subprocess.run(
                    [sys.executable, str(root / entrypoint), *task_args, "--check", "--num_envs", "2"],
                    cwd="/tmp",
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                )
                config = json.loads(result.stdout[result.stdout.index("{\n") :])
                self.assertFalse(config["simulation_launched"])
                self.assertEqual(config["task"], "Tracking-Flat-A3U-SuperMimic-v0")
                self.assertEqual(config["num_envs"], 2)
                self.assertEqual(config["motion_file"], str(root / "example/a3/CGC_Sideways_Posture_00122.npz"))

    def test_manual_reset_is_replay_boundary_not_failure_label(self):
        # No environment constructor: replace the physics step with a CPU callback.
        env = object.__new__(SuperMimicEnv)
        command = SimpleNamespace(
            fresh_reset=torch.tensor([False]), motion_indices=torch.tensor([0]), time_steps=torch.tensor([3])
        )
        env.command_manager = SimpleNamespace(get_term=lambda _: command)

        def fake_physics(_self, _action):
            _self.supermimic_termination_reasons = {"fallen": torch.tensor([False])}
            _self.supermimic_transition.update(
                next_state=torch.ones(1, 100), terminated=torch.tensor([False]), truncated=torch.tensor([False])
            )
            return {}, torch.zeros(1), torch.tensor([True]), torch.tensor([False]), {}

        from isaaclab.envs import ManagerBasedRLEnv

        with (
            patch.object(ManagerBasedRLEnv, "step", fake_physics),
            patch.object(mdp, "state_observation", return_value=torch.zeros(1, 100)),
            patch.object(mdp, "sim_context", return_value=torch.zeros(1, 33)),
        ):
            env.step(torch.zeros(1, 29))
        self.assertTrue(env.supermimic_transition["truncated"].item())
        self.assertFalse(env.supermimic_transition["terminated"].item())
        self.assertTrue(env.supermimic_termination_reasons["external_reset"].item())
        # Avoid running Isaac Lab's destructor on a deliberately unconstructed test object.
        env._is_closed = True

    def test_full_checkpoint_resume_without_simulator_or_replay_restore(self):
        math, cfg, bank, _ = fixture()
        sampler = ReturnSampler(bank.lengths, 50.0)
        command = SimpleNamespace(
            reference_bank=bank,
            return_sampler=sampler,
            motion_lengths=bank.lengths,
            motion_files=["synthetic.npz"],
            cfg=SimpleNamespace(body_names=BODY_NAMES, reference_velocity="auto"),
        )
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda _: command),
            supermimic_math=math,
            num_envs=2,
            device="cpu",
            step_dt=0.02,
            scene={"robot": SimpleNamespace(joint_names=JOINT_ORDER)},
            action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(_scale=torch.ones(2, 29))),
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("whole_body_tracking.utils.rknn_export.export_checkpoint_rknn") as rknn_export,
        ):
            runner = SuperMimicRunner(env, replace(cfg, replay_device="cpu"), Path(directory) / "run1")
            runner.iteration, runner.sim_steps = 7, 123
            sampler.update(torch.tensor([0]), torch.tensor([0.2]))
            rng_before = torch.get_rng_state().clone()
            runner.save(Path(directory) / "model.pt")
            torch.testing.assert_close(torch.get_rng_state(), rng_before)
            onnx_path = Path(directory) / "exported/policy.onnx"
            models = {
                name + ".rknn": onnx_path.parent / (name + ".onnx")
                for name in ("policy", "supermimic_encoder", "supermimic_decoder")
            }
            rknn_export.assert_called_once_with(models, Path(directory) / "model.pt")
            self.assertTrue(onnx_path.is_file())
            manifest = json.loads(onnx_path.with_suffix(".manifest.json").read_text())
            self.assertEqual(manifest["iteration"], 7)
            self.assertEqual(manifest["input_shape"], [1, 1720])
            self.assertEqual(manifest["output_shape"], [1, 29])
            self.assertEqual(manifest["validation_cases"], 3)
            restored = SuperMimicRunner(env, cfg, Path(directory) / "run2")
            restored.load(Path(directory) / "model.pt")
            self.assertEqual(restored.iteration, 7)
            self.assertEqual(restored.sim_steps, 123)
            self.assertEqual(len(restored.replay), 0)
            self.assertIsNone(restored.obs)
            runner.save(Path(directory) / "model_final.pt")
            self.assertTrue((Path(directory) / "exported/policy.onnx").is_file())
            rknn_export.assert_called_with(models, Path(directory) / "model_final.pt")

    def test_contract_rejects_joint_reordering(self):
        with self.assertRaisesRegex(ValueError, "joint_names"):
            validate_contract({"joint_names": ["a", "b"]}, {"joint_names": ["b", "a"]})

    def test_checkpoint_state_and_torchscript_roundtrip(self):
        math, cfg, bank, seed = fixture()
        alg = SuperMimic(math, cfg)
        restored = SuperMimic(math, cfg)
        alg.actor.obs_norm.update(torch.randn(32, math.layout.observation_dim) + 0.7)
        alg.actor.goal_norm.update(torch.randn(32, cfg.future_frames * math.layout.goal_frame_dim) - 0.2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            torch.save(alg.state_dict(), path)
            restored.load_state_dict(torch.load(path, weights_only=True))
            refs = bank.frames(seed["motion"], seed["frame"], 11)[0]
            goal = math.goal(refs[:, 0], refs[:, 1:])
            expected = alg.actor(seed["history"], goal)
            torch.testing.assert_close(restored.actor(seed["history"], goal), expected)
            fake_runner = SimpleNamespace(math=math, cfg=cfg, algorithm=alg, contract={})
            output = Path(directory) / "policy.pt"
            SuperMimicRunner.export(fake_runner, output)
            deployed = torch.jit.load(str(output))
            torch.testing.assert_close(deployed(seed["history"], goal), expected)

    def test_onnx_flat_input_matches_actor_with_learned_normalization(self):
        import onnxruntime as ort
        from whole_body_tracking.supermimic.exporter import export_actor_onnx

        math, cfg, _, _ = fixture()
        actor = SuperMimic(math, cfg).actor.eval()
        actor.obs_norm.update(torch.randn(32, 99) + 0.7)
        actor.goal_norm.update(torch.randn(32, 730) - 0.2)
        history, goal = torch.randn(1, 10, 99), torch.randn(1, 730)
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            output = Path(directory) / "policy.onnx"
            export_actor_onnx(actor, output)
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
            actual = session.run(None, {"observations": torch.cat((history.flatten(1), goal), -1).numpy()})[0]
            torch.testing.assert_close(torch.from_numpy(actual), actor(history, goal), rtol=2e-4, atol=2e-5)
            original = output.read_bytes()
            bad_session = Mock()
            bad_session.run.return_value = [np.full((1, 29), np.nan, dtype=np.float32)]
            with (
                patch("onnxruntime.InferenceSession", return_value=bad_session),
                self.assertRaisesRegex(ValueError, "Nonfinite"),
            ):
                export_actor_onnx(actor, output)
            self.assertEqual(output.read_bytes(), original)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
