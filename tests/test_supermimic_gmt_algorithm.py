r"""用途：
Real CPU optimization across both new protocols, push replay and compilation.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_gmt_algorithm.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import math
import unittest
from unittest.mock import patch

import torch
from test_supermimic_depth_algorithm import fixture as depth_fixture
from whole_body_tracking.supermimic.learning.gmt_algorithm import GmtDepthSuperMimic, GmtSuperMimic
from whole_body_tracking.supermimic.learning.config import GmtDepthSuperMimicCfg, GmtSuperMimicCfg
from whole_body_tracking.supermimic.mdp.gmt_randomization import apply_velocity_push
from whole_body_tracking.supermimic.learning.gmt_replay import GmtReplayBuffer
from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.learning.models import frozen


def algorithm_fixture(depth=False, compiled=False):
    original, old_replay, bank = depth_fixture()
    old_math = original.math
    tracking = GmtTrackingMath(
        GmtStateLayout(), old_math.default_q, old_math.lower, old_math.upper, kinematics=old_math.kinematics
    )
    bank.layout = tracking.layout
    config_values = dict(
        device="cpu",
        world_hidden=(24, 24),
        encoder_hidden=(24,),
        decoder_hidden=(24,),
        critic_hidden=(24,),
        horizon=3,
        world_window=2,
        world_batch_size=4,
        imagination_batch_size=4,
        world_batches=1,
        critic_epochs=1,
        critic_minibatches=2,
        replay_steps=32,
        compile_kernels=compiled,
        compile_backend="aot_eager",
        amp_dtype="none",
    )
    if depth:
        cfg = GmtDepthSuperMimicCfg(**config_values, terrain_hidden=(16,), perception_width=4, perception_batch_size=4)
        algorithm = GmtDepthSuperMimic(tracking, cfg, original.terrain)
        extras = ("depth_map", "map_pose", "query_pose", "terrain_id", "reference_origin")
    else:
        cfg = GmtSuperMimicCfg(**config_values)
        algorithm = GmtSuperMimic(tracking, cfg)
        extras = ()
    replay = GmtReplayBuffer(cfg.replay_steps, 2, extra_fields=extras)
    context = torch.zeros(2, 121)
    context[:, 0] = 0.7
    context[:, 33:] = torch.tensor([0.1, -0.1])[:, None]
    state = old_replay.data["state"][0].clone()
    for step in range(20):
        context[:, 1:30] = step * 0.0001
        action = torch.randn(2, 29) * 0.05
        push = torch.zeros(2, 6)
        if step == 5:
            push[:, 0] = 0.2
        pushed = apply_velocity_push(state, push, tracking.layout)
        target = pushed.clone()
        q, dq, root, previous = tracking.layout.unpack(target)
        q += 0.001 + 0.002 * action
        dq[:] = (0.001 + 0.002 * action) / tracking.dt
        root[:, :3] += tracking.dt * root[:, 7:10]
        root[:, 0] += 0.001
        root[:, 7:] *= 0.98
        previous.copy_(action)
        transition = dict(
            state=state,
            next_state=target,
            action=action,
            context=context.clone(),
            reward=torch.full((2,), 0.08),
            terminated=torch.tensor([step == 11, False]),
            truncated=torch.zeros(2, dtype=torch.bool),
            motion=torch.zeros(2, dtype=torch.long),
            frame=torch.full((2,), 8 + step, dtype=torch.long),
            push=push,
            push_countdown=torch.full((2,), 6 - step if step <= 5 else 156 - step, dtype=torch.long),
        )
        if depth:
            transition.update({key: old_replay.data[key][step].clone() for key in extras})
        algorithm.observe_transition(transition)
        replay.append(**transition)
        state = target
    return algorithm, replay, bank


class GmtAlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(49)

    def test_both_tasks_run_two_online_updates_and_restore_all_learners(self):
        for depth in (False, True):
            with self.subTest(depth=depth):
                algorithm, replay, bank = algorithm_fixture(depth)
                names = ("world", "actor", "critic", "perception") if depth else ("world", "actor", "critic")
                before = {name: [p.detach().clone() for p in getattr(algorithm, name).parameters()] for name in names}
                for iteration in range(2):
                    algorithm.set_iteration(iteration)
                    metrics = algorithm.fit_world(replay, bank)
                    metrics.update(algorithm.improve_policy(replay, bank))
                    self.assertTrue(all(math.isfinite(value) for value in metrics.values()), metrics)
                    for name in names:
                        self.assertTrue(
                            all(
                                p.grad is None or torch.isfinite(p.grad).all()
                                for p in getattr(algorithm, name).parameters()
                            )
                        )
                        self.assertGreater(
                            metrics[
                                {"world": "world", "actor": "actor", "critic": "critic", "perception": "perception"}[
                                    name
                                ]
                                + "_grad_norm"
                            ],
                            0,
                        )
                for name in names:
                    self.assertTrue(
                        any(
                            not torch.equal(old, new)
                            for old, new in zip(before[name], getattr(algorithm, name).parameters(), strict=True)
                        ),
                        name,
                    )
                saved = copy.deepcopy(algorithm.state_dict())
                restored = (
                    type(algorithm)(algorithm.math, algorithm.cfg, algorithm.terrain)
                    if depth
                    else type(algorithm)(algorithm.math, algorithm.cfg)
                )
                restored.load_state_dict(saved)
                for name in names:
                    for key, value in getattr(algorithm, name).state_dict().items():
                        torch.testing.assert_close(getattr(restored, name).state_dict()[key], value, rtol=0, atol=0)
                sample = replay.seeds(4, 10, "cpu")
                self.assertEqual(sample["context"].shape, (4, 121))
                self.assertEqual(sample["history_context"].shape, (4, 10, 121))
                self.assertEqual(replay.data["context"].shape[-1], 29)

    def test_compiled_aot_eager_has_finite_actor_gradients_for_both_tasks(self):
        for depth in (False, True):
            with self.subTest(depth=depth):
                algorithm, replay, bank = algorithm_fixture(depth, compiled=True)
                metrics = algorithm.fit_world(replay, bank)
                metrics.update(algorithm.improve_policy(replay, bank))
                self.assertTrue(all(math.isfinite(value) for value in metrics.values()), metrics)
                self.assertGreater(metrics["actor_grad_norm"], 0)
                self.assertTrue(
                    all(p.grad is None or torch.isfinite(p.grad).all() for p in algorithm.actor.parameters())
                )
        torch._dynamo.reset()

    def test_imagination_uses_current_reference_frame_and_torso_actor_goal(self):
        for depth in (False, True):
            with self.subTest(depth=depth):
                algorithm, replay, bank = algorithm_fixture(depth)
                # Distinct q per frame makes a one-frame temporal shift observable.
                bank.tensors["joint_pos"][:, 0] = torch.arange(len(bank.tensors["joint_pos"])) * 0.001
                seed = algorithm.sample_valid_starts(replay, bank)
                algorithm.prepare_seed(seed, bank)
                captured = []
                original = algorithm.actor_goal

                def record(state, refs, method=original, records=captured):
                    goal = method(state, refs)
                    records.append((state.detach().clone(), refs.detach().clone(), goal.detach().clone()))
                    return goal

                with (
                    patch.object(algorithm, "_actor_goal", side_effect=record),
                    frozen(algorithm.world, algorithm.critic),
                ):
                    loss, data = algorithm.imagine(seed, bank)
                state, refs, goal = captured[0]
                torch.testing.assert_close(goal.reshape(4, 10, 64)[:, 0, 0], seed["frame"] * 0.001)
                torch.testing.assert_close(goal, algorithm.math.actor_goal(state, refs[:, :10]))
                expected_features = algorithm.critic_batch(data["critic_inputs"])
                self.assertEqual(expected_features.shape[-1], 1632 if depth else 1002)
                self.assertTrue(torch.isfinite(loss))

    def test_push_is_applied_before_normalization_and_world_prediction_once(self):
        for depth in (False, True):
            with self.subTest(depth=depth):
                algorithm, replay, _ = algorithm_fixture(depth)
                batch = replay.latest_windows(2, 2, "cpu")
                transition = {key: value[:, 0] for key, value in batch.items() if key not in ("episode", "valid")}
                transition["push"] = torch.tensor([[0.4, -0.1, 0.2, 0.3, 0.0, -0.1]]).expand(2, -1)
                pushed = algorithm.transition_state(transition["state"], transition)
                transition["next_state"] = pushed.clone()
                # A pure externally applied kick should yield zero learned state delta.
                algorithm.world.input_norm.count.zero_()
                algorithm.world.output_norm.count.zero_()
                algorithm.observe_transition(transition)
                torch.testing.assert_close(algorithm.world.output_norm.mean, torch.zeros(70), atol=1e-6, rtol=0)
                expected = (
                    algorithm.world.inputs(
                        pushed,
                        transition["action"],
                        transition["context"],
                        algorithm.ground_features(pushed, transition["terrain_id"]),
                    )
                    if depth
                    else algorithm.world.inputs(pushed, transition["action"], transition["context"])
                )
                torch.testing.assert_close(algorithm.world.input_norm.mean, expected.mean(0))
                q, dq, root, previous = algorithm.math.layout.unpack(pushed)
                original_root = algorithm.math.layout.unpack(transition["state"])[2]
                torch.testing.assert_close(root[:, 7:] - original_root[:, 7:], transition["push"])
                torch.testing.assert_close(q, transition["state"][:, :29])
                torch.testing.assert_close(dq, transition["state"][:, 29:58])
                torch.testing.assert_close(previous, transition["state"][:, 71:])
                seed = dict(push_countdown=torch.tensor([1, 100]))
                schedule = torch.stack(algorithm.imagination_pushes(seed))
                self.assertGreater(schedule[0, 0].abs().sum().item(), 0)
                self.assertEqual(schedule[1:, 0].abs().sum().item(), 0)
                self.assertEqual(schedule[:, 1].abs().sum().item(), 0)

    def test_depth_actor_keeps_camera_and_raw_reference_while_critic_receives_adapted_target(self):
        algorithm, replay, bank = algorithm_fixture(True)
        seed = algorithm.sample_valid_starts(replay, bank)
        algorithm.prepare_seed(seed, bank)
        raw, _ = algorithm.raw_references(bank, seed["motion"], seed["frame"], 14, seed["reference_origin"])
        goal = algorithm.actor_goal(seed["state"], raw[:, :11])
        camera = algorithm.camera_features(seed["depth_map"], seed["query_pose"])
        action = algorithm.actor(seed["history"], goal, camera)
        original_ground = algorithm.ground_features(seed["state"], seed["terrain_id"])
        algorithm.terrain.heights.add_(0.2)
        changed_ground = algorithm.ground_features(seed["state"], seed["terrain_id"])
        self.assertGreater((changed_ground - original_ground).abs().max().item(), 0.19)
        torch.testing.assert_close(
            algorithm.camera_features(seed["depth_map"], seed["query_pose"]), camera, rtol=0, atol=0
        )
        torch.testing.assert_close(algorithm.actor(seed["history"], goal, camera), action, rtol=0, atol=0)
        adapted = raw.clone()
        adapted[..., :29] += 0.1
        self.assertIs(algorithm.critic_reference_windows(raw, adapted), adapted)
        self.assertEqual(algorithm.target_reference_count(), algorithm.cfg.horizon + algorithm.cfg.future_frames + 1)


if __name__ == "__main__":
    unittest.main()
