r"""用途：
Recovery labels and invalid-physics masks across replay, learners and logs.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_recovery_integration.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_supermimic_recovery import fixture
from whole_body_tracking.supermimic.learning.gmt_algorithm import GmtSuperMimic
from whole_body_tracking.supermimic.learning.config import GmtFallRecoverySuperMimicCfg, GmtSuperMimicCfg
from whole_body_tracking.supermimic.learning.gmt_replay import GmtReplayBuffer
from whole_body_tracking.supermimic.gmt_runner import GmtSuperMimicRunner
from whole_body_tracking.supermimic.mdp.gmt_state import GmtTrackingMath
from whole_body_tracking.supermimic.learning.models import RunningNorm
from whole_body_tracking.supermimic.mdp.reference import ReferenceBank
from whole_body_tracking.supermimic.runner import SuperMimicRunner, validate_contract


def algorithm_fixture(count=2, *, fall_recovery=True):
    math, state, context = fixture(count)
    if not fall_recovery:
        math = GmtTrackingMath(math.layout, math.default_q, math.lower, math.upper, kinematics=math.kinematics)
    cfg_type = GmtFallRecoverySuperMimicCfg if fall_recovery else GmtSuperMimicCfg
    cfg = cfg_type(
        device="cpu", world_hidden=(16,), encoder_hidden=(16,), decoder_hidden=(16,), critic_hidden=(16,),
        compile_kernels=False, amp_dtype="none", horizon=2, world_window=2, world_batch_size=2,
        imagination_batch_size=2, world_batches=1, critic_epochs=1, critic_minibatches=1,
    )
    return GmtSuperMimic(math, cfg, push_enabled=False), state, context


def transition(algorithm, state, context, step):
    value = state.clone()
    value[:, 0] += step * 0.001
    next_state = value.clone()
    next_state[:, 0] += 0.001
    action = torch.full((len(value), 29), 0.01 * (step + 1))
    next_state[:, algorithm.math.layout.physical_dim:] = action
    return dict(
        state=value, next_state=next_state, action=action, context=context.clone(), reward=torch.zeros(len(value)),
        terminated=torch.tensor([step == 1, step == 2]), truncated=torch.zeros(len(value), dtype=torch.bool),
        motion=torch.zeros(len(value), dtype=torch.long), frame=torch.full((len(value),), step),
        push=torch.zeros(len(value), 6), push_countdown=torch.full((len(value),), 200 - step),
        recovering=torch.tensor([step < 2, True]),
        episode_step=torch.tensor([148 + step if step < 2 else step - 2, 20 + step]),
        physics_valid=torch.tensor([step != 1, step != 2]),
    )


class RecoveryReplayIntegrationTests(unittest.TestCase):
    def test_invalid_transition_masks_itself_and_all_later_window_steps(self):
        algorithm, state, context = algorithm_fixture()
        replay = GmtReplayBuffer(
            4, 2, layout=algorithm.math.layout, extra_fields=("recovering", "episode_step", "physics_valid")
        )
        for step in range(4):
            replay.append(**transition(algorithm, state, context, step))
        batch = replay.latest_windows(2, 4, "cpu")
        self.assertEqual(batch["valid"].tolist(), [[True, False, False, False], [True, True, False, False]])
        self.assertEqual(batch["recovering"][0].tolist(), [True, True, False, False])
        self.assertEqual(batch["episode_step"][0].tolist(), [148, 149, 0, 1])
        self.assertEqual(batch["state"].shape, (2, 4, 108))
        self.assertEqual(batch["context"].shape, (2, 4, 133))
        torch.testing.assert_close(batch["action"], batch["next_state"][..., 79:])
        with patch.object(replay, "_starts", return_value=(torch.tensor([1, 2]), torch.tensor([0, 0]))):
            sample = replay.seeds(2, 4, "cpu")
        self.assertEqual(sample["recovering"].tolist(), [True, False])
        self.assertEqual(sample["episode_step"].tolist(), [149, 0])
        self.assertEqual(sample["history_frame"][1].tolist(), [2, 2, 2, 2])
        self.assertEqual(sample["physics_valid"].tolist(), [False, True])
        torch.manual_seed(11)
        for _ in range(5):
            accepted = algorithm.sample_valid_starts(replay, SimpleNamespace(lengths=torch.tensor([1000])))
            self.assertTrue(accepted["physics_valid"].all())
            self.assertEqual(accepted["recovering"].shape, (2,))
            self.assertEqual(accepted["episode_step"].shape, (2,))

    def test_imagination_seed_filter_excludes_invalid_even_when_horizon_is_available(self):
        algorithm, _, _ = algorithm_fixture()
        sample = dict(
            frame=torch.arange(4), motion=torch.zeros(4, dtype=torch.long), physics_valid=torch.tensor([False, True, False, True]),
            recovering=torch.tensor([True, False, True, True]), episode_step=torch.tensor([149, 1, 0, 150]),
        )
        replay = SimpleNamespace(seeds=lambda *args: sample)
        seed = algorithm.sample_valid_starts(replay, SimpleNamespace(lengths=torch.tensor([1000])))
        self.assertEqual(seed["frame"].tolist(), [1, 3])
        self.assertEqual(seed["recovering"].tolist(), [False, True])
        self.assertEqual(seed["episode_step"].tolist(), [1, 150])

    def test_invalid_and_later_targets_do_not_change_world_loss_or_gradients(self):
        algorithm, state, context = algorithm_fixture()
        algorithm.cfg.world_window = 4
        replay = GmtReplayBuffer(
            4, 2, layout=algorithm.math.layout, extra_fields=("recovering", "episode_step", "physics_valid")
        )
        for step in range(4):
            replay.append(**transition(algorithm, state, context, step))
        batch = replay.latest_windows(2, 4, "cpu")
        loss, first, last = algorithm.world_loss(batch)
        loss.backward()
        gradients = [value.grad.clone() for value in algorithm.world.parameters()]
        changed = {key: value.clone() for key, value in batch.items()}
        changed["next_state"][..., 0] += (~batch["valid"]) * 1000
        algorithm.world.zero_grad(set_to_none=True)
        changed_loss, changed_first, changed_last = algorithm.world_loss(changed)
        changed_loss.backward()
        for actual, expected in ((changed_loss, loss), (changed_first, first), (changed_last, last)):
            torch.testing.assert_close(actual, expected)
        for parameter, expected in zip(algorithm.world.parameters(), gradients, strict=True):
            torch.testing.assert_close(parameter.grad, expected)
        changed["valid"].zero_()
        algorithm.world.zero_grad(set_to_none=True)
        loss, first, last = algorithm.world_loss(changed)
        self.assertEqual(loss.item(), 0)
        self.assertEqual(first.item(), 0)
        self.assertEqual(last.item(), 0)
        loss.backward()
        for parameter in algorithm.world.parameters():
            self.assertFalse(parameter.grad.any())


class MaskedNormalizationTests(unittest.TestCase):
    def test_masked_statistics_match_filtered_samples_with_nonfinite_invalid_rows(self):
        eager, compiled, expected = RunningNorm(3), RunningNorm(3), RunningNorm(3)
        update = torch.compile(compiled.update, backend="aot_eager", fullgraph=True)
        batches = (
            (torch.tensor([[1., 3., 5.], [float("nan"), float("inf"), -float("inf")], [2., 4., 8.]]), torch.tensor([True, False, True])),
            (torch.full((3, 3), float("nan")), torch.zeros(3, dtype=torch.bool)),
            (torch.tensor([[3., 0., 9.], [2e30, -2e30, 1e30], [4., 1., 3.]]), torch.tensor([True, False, True])),
        )
        for values, valid in batches:
            eager.update(values, valid)
            update(values, valid)
            if valid.any():
                expected.update(values[valid])
            for actual in (eager, compiled):
                for key, value in expected.state_dict().items():
                    torch.testing.assert_close(actual.state_dict()[key], value)
        self.assertEqual(eager.count.item(), 4)
        torch._dynamo.reset()

    def test_world_normalizers_ignore_invalid_physics_in_compiled_collection(self):
        algorithm, state, context = algorithm_fixture()
        expected = copy.deepcopy(algorithm)
        data = transition(algorithm, state, context, 0)
        data["physics_valid"] = torch.tensor([False, True])
        data["state"][0] = float("nan")
        data["next_state"][0] = float("inf")
        data["action"][0] = float("nan")
        update = torch.compile(algorithm.observe_transition, backend="aot_eager", fullgraph=True)
        update(data)
        expected.observe_transition({key: value[1:] for key, value in data.items()})
        for name in ("input_norm", "output_norm"):
            actual_norm, expected_norm = getattr(algorithm.world, name), getattr(expected.world, name)
            self.assertEqual(actual_norm.count.item(), 1)
            for key, value in expected_norm.state_dict().items():
                torch.testing.assert_close(actual_norm.state_dict()[key], value)
        before = {key: value.clone() for key, value in algorithm.world.state_dict().items()}
        data["physics_valid"].zero_()
        update(data)
        for key, value in before.items():
            torch.testing.assert_close(algorithm.world.state_dict()[key], value)
        torch._dynamo.reset()


class RecoveryImaginationTests(unittest.TestCase):
    def test_hooks_match_real_grace_boundary_and_compile_with_finite_gradients(self):
        algorithm, state, context = algorithm_fixture()
        down = state.clone()
        algorithm.math.layout.unpack(down)[2][:, 2] = 0.05
        states = down[None].expand(2, -1, -1).clone()
        references = state[None].expand_as(states)
        seed = dict(recovering=torch.tensor([True, False]), episode_step=torch.tensor([149, 149]))
        expected = torch.stack([
            algorithm.math.continuation(states[t], references[t], seed["recovering"], seed["episode_step"] + t)
            for t in range(2)
        ])
        hard = torch.stack([
            algorithm.math.terminated(states[t], references[t], seed["recovering"], seed["episode_step"] + t)
            for t in range(2)
        ])
        self.assertEqual(hard.tolist(), [[False, True], [True, True]])
        self.assertEqual(expected[0, 0], 1)
        self.assertLess(expected[1, 0], 0.01)
        compiled_continuation = torch.compile(algorithm.imagination_continuation, backend="aot_eager", fullgraph=True)
        compiled_reward = torch.compile(algorithm.imagination_reward_terms, backend="aot_eager", fullgraph=True)
        gradients = []
        for reward, continuation in (
            (algorithm.imagination_reward_terms, algorithm.imagination_continuation),
            (compiled_reward, compiled_continuation),
        ):
            predicted = states.clone().requires_grad_()
            actual = continuation(seed, predicted, references)
            torch.testing.assert_close(actual, expected)
            terms = reward(seed, references, torch.zeros(2, 2, 29), predicted, references, context)
            expected_terms = algorithm.math.reward_terms(
                references, torch.zeros(2, 2, 29), predicted, references, context, recovering=seed["recovering"]
            )
            for key, value in expected_terms.items():
                torch.testing.assert_close(terms[key], value)
            (sum(terms.values()) + actual).sum().backward()
            self.assertTrue(torch.isfinite(predicted.grad).all())
            gradients.append(predicted.grad.clone())
        torch.testing.assert_close(*gradients)
        torch._dynamo.reset()


class RecoveryLoggingTests(unittest.TestCase):
    def test_collection_uses_sample_weighted_error_and_episode_weighted_survival(self):
        runner = object.__new__(GmtSuperMimicRunner)
        runner.env = SimpleNamespace(
            cfg=SimpleNamespace(passive_foot=True, fall_recovery=True), device="cpu", step_dt=0.02
        )
        runner.collection_metrics = {}
        batches = (
            (torch.tensor([10., 500., 900.]), dict(
                recovering=torch.tensor([True, True, False]), physics_valid=torch.tensor([True, False, True]),
                terminated=torch.tensor([True, False, False]), truncated=torch.zeros(3, dtype=torch.bool),
                episode_step=torch.tensor([9, 1, 2]),
            )),
            (torch.tensor([30., 50., 900.]), dict(
                recovering=torch.tensor([True, True, False]), physics_valid=torch.ones(3, dtype=torch.bool),
                terminated=torch.tensor([True, False, False]), truncated=torch.tensor([False, True, False]),
                episode_step=torch.tensor([19, 29, 2]),
            )),
        )

        def collect(_steps):
            for error, batch in batches:
                runner.env.supermimic_tracking_metrics = {"mpjpe": error}
                runner.record_transition_metrics(batch)
            return "collected"

        with patch.object(SuperMimicRunner, "collect", side_effect=collect):
            self.assertEqual(runner.collect(2), "collected")
        self.assertEqual(runner.collection_metrics["motion/mpjpe_recovery"], 30)
        self.assertEqual(runner.collection_metrics["recovery_steps"], 3)
        self.assertEqual(runner.collection_metrics["recovery_episodes_ended"], 3)
        self.assertEqual(runner.collection_metrics["physics_invalid_steps"], 1)
        self.assertAlmostEqual(runner.collection_metrics["recovery_survival_time"], 0.4, places=6)


class TaskSplitIntegrationTests(unittest.TestCase):
    def runner_fixture(self, *, fall_recovery):
        from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets

        task = "Tracking-Flat-A3U-SuperMimic-gmt" + ("-fall-recovery" if fall_recovery else "") + "-v0"
        cfg, _ = resolve_env_cfg_with_presets(task, agent_cfg_entry_point=None)
        algorithm, _, _ = algorithm_fixture(fall_recovery=fall_recovery)
        math = algorithm.math
        command = SimpleNamespace(cfg=SimpleNamespace(
            body_names=math.kinematics.body_names, reference_velocity="auto", play_mode=False,
        ))

        class Scene(dict):
            terrain = SimpleNamespace()

        env = SimpleNamespace(
            cfg=cfg, device="cpu", num_envs=2, step_dt=math.dt,
            scene=Scene(robot=SimpleNamespace(joint_names=math.kinematics.joint_names)),
            command_manager=SimpleNamespace(get_term=lambda _: command),
            action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(
                _scale=torch.ones(1, 29), _joint_names=list(math.kinematics.joint_names[:29]))),
            supermimic_math=math, gmt_nominal_robot_contract={"test": "cached nominal parameters"},
        )
        runner = object.__new__(GmtSuperMimicRunner)
        runner.env, runner.math, runner.cfg, runner.command = env, math, algorithm.cfg, command
        runner.collection_metrics = {}
        return runner, task

    def test_runtime_math_selection_uses_fall_recovery_flag_separately_from_passive_foot(self):
        from whole_body_tracking.supermimic.mdp.recovery import RecoveryTrackingMath
        from whole_body_tracking.tasks.supermimic import gmt_mdp

        for fall in (False, True):
            with self.subTest(fall_recovery=fall):
                runner, _ = self.runner_fixture(fall_recovery=fall)
                env, math = runner.env, runner.math
                del env.supermimic_math
                env.scene["robot"].data = SimpleNamespace(
                    default_joint_pos=math.default_q[None],
                    soft_joint_pos_limits=torch.stack((math.lower, math.upper), -1)[None],
                    joint_stiffness=torch.full((1, math.layout.joints), 80.0),
                    joint_damping=torch.full((1, math.layout.joints), 3.0),
                )
                runner.command.reference_bank = SimpleNamespace(kinematics=math.kinematics)
                with patch.object(gmt_mdp, "snapshot_nominal_robot", return_value={"nominal": True}):
                    actual = gmt_mdp.tracking_math(env)
                self.assertIs(type(actual), RecoveryTrackingMath if fall else GmtTrackingMath)
                self.assertEqual(actual.sonic_rewards is not None, not fall)
                self.assertEqual(actual.layout.state_dim, 108)
                self.assertEqual(actual.layout.action_dim, 29)
                self.assertEqual(hasattr(actual, "stand_anchor_z"), fall)

    def test_replay_contract_and_logging_expose_recovery_only_in_new_task(self):
        contracts = []
        for fall in (False, True):
            with self.subTest(fall_recovery=fall):
                runner, task = self.runner_fixture(fall_recovery=fall)
                replay = runner.make_replay()
                tags = runner.extra_metric_tags()
                contract = runner.make_contract()
                contracts.append(contract)
                self.assertEqual(contract["task"], task)
                self.assertEqual(contract["fall_recovery"], fall)
                self.assertTrue(contract["passive_foot"] and contract["sampling_numerical_safety"])
                self.assertEqual(contract["state_dim"], 108)
                self.assertEqual(contract["context_schema"]["size"], 133)
                self.assertEqual("recovery" in contract, fall)
                self.assertEqual("536f18d" in contract["upstream_commits"], fall)
                self.assertIn("6a9ba33", contract["upstream_commits"])
                self.assertIn("physics_valid", replay.extra_fields)
                self.assertEqual("recovering" in replay.extra_fields, fall)
                self.assertEqual("episode_step" in replay.extra_fields, fall)
                self.assertIn("physics_invalid_steps", tags)
                self.assertEqual("motion/mpjpe_recovery" in tags, fall)
                self.assertEqual("termination/recovery_height" in tags, fall)
                self.assertEqual("termination/recovery_tilt" in tags, fall)
                self.assertEqual("recovery_survival_time" in tags, fall)
                self.assertEqual(hasattr(runner.math, "recovery"), fall)
        with self.assertRaisesRegex(ValueError, "contract mismatch"):
            validate_contract(*contracts)

    def test_ordinary_collection_reports_physics_failures_without_recovery_statistics(self):
        runner, _ = self.runner_fixture(fall_recovery=False)

        def collect(_steps):
            runner.record_transition_metrics({"physics_valid": torch.tensor([False, True])})
            runner.record_transition_metrics({"physics_valid": torch.tensor([True, True])})
            return "collected"

        with patch.object(SuperMimicRunner, "collect", side_effect=collect):
            self.assertEqual(runner.collect(2), "collected")
        self.assertEqual(runner.collection_metrics, {"physics_invalid_steps": 1})

    def test_ordinary_passive_task_trains_world_actor_and_critic_without_recovery_labels(self):
        torch.manual_seed(31)
        algorithm, state, context = algorithm_fixture(fall_recovery=False)
        self.assertIs(type(algorithm.math), GmtTrackingMath)
        replay = GmtReplayBuffer(16, 2, layout=algorithm.math.layout, extra_fields=("physics_valid",))
        bodies = algorithm.math.bodies(state[:1]).detach()
        length = 100
        tensors = dict(
            joint_pos=torch.zeros(length, 29), joint_vel=torch.zeros(length, 29),
            body_pos_w=bodies[..., :3].expand(length, -1, -1).clone(),
            body_quat_w=bodies[..., 3:7].expand(length, -1, -1).clone(),
            body_lin_vel_w=bodies[..., 7:10].expand(length, -1, -1).clone(),
            body_ang_vel_w=bodies[..., 10:13].expand(length, -1, -1).clone(),
        )
        bank = ReferenceBank(
            tensors, torch.tensor([0, length]), torch.tensor([length]), algorithm.math.layout,
            algorithm.math.kinematics, ["link"],
        )
        for step in range(12):
            data = transition(algorithm, state, context, step)
            data.pop("recovering")
            data.pop("episode_step")
            # Vary physical deltas so a zero-initialized world model returning
            # the target normalizer's mean is not already a perfect predictor.
            q, dq, _, _ = algorithm.math.layout.unpack(data["next_state"])
            q[:, 0] += step * 0.0002
            dq[:, 0] = step * 0.01
            algorithm.observe_transition(data)
            replay.append(**data)
        self.assertNotIn("recovering", replay.data)
        self.assertNotIn("episode_step", replay.data)
        before = {
            name: [parameter.detach().clone() for parameter in getattr(algorithm, name).parameters()]
            for name in ("world", "actor", "critic")
        }
        for iteration in range(2):
            algorithm.set_iteration(iteration)
            metrics = algorithm.fit_world(replay, bank)
            metrics.update(algorithm.improve_policy(replay, bank))
            self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()), metrics)
            for name in before:
                self.assertGreater(metrics[name + "_grad_norm"], 0, (name, iteration, metrics))
        for name, old in before.items():
            self.assertTrue(any(
                not torch.equal(previous, actual)
                for previous, actual in zip(old, getattr(algorithm, name).parameters(), strict=True)
            ), name)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
