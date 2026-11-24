r"""用途：
CPU-only integration of depth perception, replay, dynamics and actor learning.

Load the pure SuperMimic package directly so these tests do not import or start
Isaac Lab. Robot FK uses the repository's URDF/USD through the same description
reader as production, with explicit joint/body lists read from source literals.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_algorithm.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import ast
import copy
import importlib
import math
import sys
import unittest
from pathlib import Path

import torch
from torch import nn

SOURCE = Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking"
PACKAGE = "_gmt_depth_algorithm_test"
if PACKAGE not in sys.modules:
    # Execute the pure subpackage initializer without importing
    # whole_body_tracking's IsaacLab registration.
    spec = importlib.util.spec_from_file_location(
        PACKAGE, SOURCE / "supermimic/__init__.py",
        submodule_search_locations=[str(SOURCE / "supermimic")],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = package
    spec.loader.exec_module(package)


def module(name):
    return importlib.import_module(f"{PACKAGE}.{name}")


def literal(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"No literal {name} in {path}")


def kinematics():
    """Construct production A3U FK without its Isaac task-registration imports."""
    kin_module = module("mdp.kinematics")
    kin = object.__new__(kin_module.A3UKinematics)
    nn.Module.__init__(kin)
    kin.joint_names = tuple(literal(SOURCE / "robots/a3u_names.py", "JOINT_ORDER"))
    kin.body_names = tuple(literal(SOURCE / "robots/a3u_names.py", "TRACKED_BODY_NAMES"))
    nodes, kin.parents, kin.joints, pos, rot, axes, com, kin.asset_hash = kin_module._description(
        kin.joint_names, kin.body_names
    )
    kin.tracked = [nodes.index(name) for name in kin.body_names]
    kin.register_buffer("offset_pos", torch.tensor(pos))
    kin.register_buffer("offset_quat", torch.tensor(rot))
    axes = torch.tensor(axes)
    kin.register_buffer("axes", axes / axes.norm(dim=-1, keepdim=True))
    kin.register_buffer("com", torch.tensor(com))
    mask = torch.zeros(len(kin.body_names), 1)
    mask[kin.body_names.index("torso_Link")] = 1
    kin.register_buffer("torso_mask", mask)
    return kin


def fixture():
    state_module = module("mdp.state")
    layout = state_module.StateLayout()
    kin = kinematics()
    default = torch.zeros(29)
    for index, name in enumerate(kin.joint_names):
        if "hip_pitch" in name or "ankle_pitch" in name:
            default[index] = -0.2
        elif "knee" in name:
            default[index] = 0.4
    tracking = state_module.TrackingMath(
        layout, default, torch.full((29,), -2.0), torch.full((29,), 2.0), kinematics=kin
    )
    cfg = module("learning.config").DepthSuperMimicCfg(
        compile_kernels=False,
        amp_dtype="none",
        device="cpu",
        world_hidden=(24, 24),
        encoder_hidden=(24,),
        decoder_hidden=(24,),
        critic_hidden=(24,),
        terrain_hidden=(16,),
        terrain_latent_dim=8,
        perception_width=4,
        history_length=3,
        future_frames=3,
        horizon=3,
        world_window=2,
        world_batch_size=4,
        imagination_batch_size=4,
        perception_batch_size=4,
        world_batches=1,
        critic_epochs=1,
        critic_minibatches=2,
        replay_steps=32,
    )
    q = default[None].clone()
    dq = torch.zeros_like(q)
    root = torch.zeros(1, 13)
    root[:, 2], root[:, 6] = 0.95, 1
    bodies = kin(root, q, dq, com_velocity=False)
    length = 64
    tensors = {
        "joint_pos": q.expand(length, -1).clone(),
        "joint_vel": dq.expand(length, -1).clone(),
        "body_pos_w": bodies[:, :, :3].expand(length, -1, -1).clone(),
        "body_quat_w": bodies[:, :, 3:7].expand(length, -1, -1).clone(),
        "body_lin_vel_w": bodies[:, :, 7:10].expand(length, -1, -1).clone(),
        "body_ang_vel_w": bodies[:, :, 10:13].expand(length, -1, -1).clone(),
    }
    bank = module("mdp.reference").ReferenceBank(
        tensors, torch.tensor([0]), torch.tensor([length]), layout, kinematics=kin, velocity_modes=["link"]
    )
    heights = torch.zeros(2, 81, 81)
    heights[1, :, 43:] = 0.04
    terrain = module("mdp.terrain").TerrainMap(heights, [-2, -2], 0.05)
    algorithm = module("learning.depth_algorithm").DepthSuperMimic(tracking, cfg, terrain)
    replay = module("learning.replay").ReplayBuffer(
        cfg.replay_steps, 2, extra_fields=("depth_map", "map_pose", "query_pose", "terrain_id", "reference_origin")
    )
    state = layout.pack(q, dq, root, torch.zeros_like(q)).expand(2, -1).clone()
    context = torch.zeros(2, layout.context_dim)
    context[:, 0] = 0.7
    ids = torch.tensor([0, 1])
    reference_origin = root[:, :7].expand(2, -1).clone()
    for step in range(24):
        action = torch.randn(2, 29) * 0.05
        target = state.clone()
        target_q, target_dq, target_root, previous = layout.unpack(target)
        target_q += 0.001 + 0.002 * action
        target_dq[:] = (0.001 + 0.002 * action) / tracking.dt
        target_root[:, 0] += 0.001
        previous.copy_(action)
        capture = layout.unpack(state)[2][:, :7].clone()
        depth_map = terrain.scan(capture, ids)
        depth_map[:, 0] = -depth_map[:, 0] + 0.01  # Measured depth has a small supervised height bias.
        depth_map[:, :, :, :2] = 0  # A blind camera region stays blind, even on the flat tile.
        algorithm.world.observe(state, action, context, target, algorithm.ground_features(state, ids))
        replay.append(
            state=state,
            next_state=target,
            action=action,
            context=context,
            reward=torch.full((2,), 0.08),
            terminated=torch.tensor([step == 11, False]),
            truncated=torch.zeros(2, dtype=torch.bool),
            motion=torch.zeros(2, dtype=torch.long),
            frame=torch.full((2,), 8 + step, dtype=torch.long),
            depth_map=depth_map,
            map_pose=capture,
            query_pose=module("learning.depth_algorithm").identity_pose(state),
            terrain_id=ids,
            reference_origin=reference_origin,
        )
        state = target
    return algorithm, replay, bank


class DepthAlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.algorithm, self.replay, self.bank = fixture()

    def test_two_online_iterations_update_all_four_learners_with_finite_gradients(self):
        names = ("world", "actor", "critic", "perception")
        before = {name: [p.detach().clone() for p in getattr(self.algorithm, name).parameters()] for name in names}
        for iteration in range(2):
            self.algorithm.set_iteration(iteration)
            metrics = self.algorithm.fit_world(self.replay, self.bank)
            metrics.update(self.algorithm.improve_policy(self.replay, self.bank))
            self.assertTrue(all(math.isfinite(value) for value in metrics.values()), metrics)
            for key in ("world_grad_norm", "actor_grad_norm", "critic_grad_norm", "perception_grad_norm"):
                self.assertGreater(metrics[key], 0, key)
            for name in names:
                self.assertTrue(
                    all(
                        p.grad is None or torch.isfinite(p.grad).all()
                        for p in getattr(self.algorithm, name).parameters()
                    )
                )
        for name in names:
            changed = any(
                not torch.equal(old, new)
                for old, new in zip(before[name], getattr(self.algorithm, name).parameters(), strict=True)
            )
            self.assertTrue(changed, name)
        self.assertEqual(self.algorithm.cfg.world_only_iterations, 0)

    def test_geometry_truth_changes_privileged_features_but_not_camera_actor_inputs(self):
        seed = self.replay.seeds(2, self.algorithm.cfg.history_length, "cpu")
        self.algorithm.prepare_seed(seed, self.bank)
        refs, _ = self.algorithm.raw_references(self.bank, seed["motion"], seed["frame"], 4, seed["reference_origin"])
        goal = self.algorithm.math.goal(refs[:, 0], refs[:, 1:])
        observed = self.algorithm.camera_features(seed["depth_map"], seed["query_pose"])
        original_action = self.algorithm.actor(seed["history"], goal, observed)
        truth = self.algorithm.ground_features(seed["state"], seed["terrain_id"])
        self.algorithm.terrain.heights.add_(0.5)
        changed_truth = self.algorithm.ground_features(seed["state"], seed["terrain_id"])
        self.assertGreater((truth - changed_truth).abs().amax().item(), 0.4)
        changed_observed = self.algorithm.camera_features(seed["depth_map"], seed["query_pose"])
        torch.testing.assert_close(changed_observed, observed, rtol=0, atol=0)
        torch.testing.assert_close(
            self.algorithm.actor(seed["history"], goal, changed_observed), original_action, rtol=0, atol=0
        )
        known = changed_observed[:, 315:]
        self.assertTrue((known == 0).any())

    def test_imagination_query_starts_at_odometry_estimate_and_ignores_global_translation(self):
        geometry = module("mdp.geometry")
        query_fn = module("learning.depth_algorithm").predicted_query_pose
        seed = self.replay.seeds(2, 3, "cpu")
        root = self.algorithm.math.layout.unpack(seed["state"])[2]
        estimated = seed["query_pose"].clone()
        estimated[:, :3] = torch.tensor([0.03, -0.02, 0.01])
        estimated[:, 3:7] = geometry.quat_exp(torch.tensor([[0.0, 0.0, 0.1]])).expand(2, -1)
        torch.testing.assert_close(query_fn(root, root, estimated), estimated)
        next_root = root.clone()
        next_root[:, :3] += torch.tensor([0.1, 0.02, 0.01])
        next_root[:, 3:7] = geometry.quat_exp(torch.tensor([[0.0, 0.0, 0.2]])).expand(2, -1)
        pose = query_fn(root, next_root, estimated)
        shift = torch.tensor([25.0, -10.0, 3.0])
        translated_start, translated_next = root.clone(), next_root.clone()
        translated_start[:, :3] += shift
        translated_next[:, :3] += shift
        torch.testing.assert_close(query_fn(translated_start, translated_next, estimated), pose, atol=2e-6, rtol=1e-5)
        next_root.requires_grad_()
        query_fn(root, next_root, estimated)[:, :3].sum().backward()
        self.assertTrue(torch.isfinite(next_root.grad).all())
        self.assertGreater(next_root.grad.abs().sum().item(), 0)

    def test_terminal_masks_ignore_post_reset_world_targets_and_pad_history(self):
        replay_module = module("learning.replay")
        replay = replay_module.ReplayBuffer(4, 2, extra_fields=self.replay.extra_fields)
        for step in range(2):
            row = {key: value[step].clone() for key, value in self.replay.data.items() if key != "episode"}
            row["terminated"][:] = step == 0
            replay.append(**row)
        batch = replay.latest_windows(2, 2, "cpu")
        torch.testing.assert_close(batch["valid"], torch.tensor([[True, False], [True, False]]))
        baseline = self.algorithm.world_loss(batch)[0]
        batch["next_state"][:, 1, :29] += 20
        torch.testing.assert_close(self.algorithm.world_loss(batch)[0], baseline)
        # Force all sampled histories to begin after the terminal transition.
        replay._starts = lambda count, window: (
            torch.ones(count, dtype=torch.long),
            torch.zeros(count, dtype=torch.long),
        )
        seed = replay.seeds(2, 3, "cpu")
        torch.testing.assert_close(seed["history_frame"], seed["frame"][:, None].expand(-1, 3))
        self.algorithm.prepare_seed(seed, self.bank)
        self.assertTrue(torch.isfinite(seed["history"]).all())

    def test_checkpoint_restores_perception_models_and_optimizer_state(self):
        self.algorithm.fit_world(self.replay)
        self.algorithm.improve_policy(self.replay, self.bank)
        saved = copy.deepcopy(self.algorithm.state_dict())
        restored = module("learning.depth_algorithm").DepthSuperMimic(
            self.algorithm.math, self.algorithm.cfg, self.algorithm.terrain
        )
        restored.load_state_dict(saved)
        for name in ("world", "actor", "critic", "perception"):
            expected = getattr(self.algorithm, name).state_dict()
            actual = getattr(restored, name).state_dict()
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        for name in ("world_optimizer", "actor_optimizer", "critic_optimizer", "perception_optimizer"):
            expected = getattr(self.algorithm, name).state_dict()
            actual = getattr(restored, name).state_dict()
            self.assertEqual(actual["param_groups"], expected["param_groups"])
            self.assertEqual(actual["state"].keys(), expected["state"].keys())
            self.assertTrue(actual["state"])
            for parameter, state in expected["state"].items():
                for key, value in state.items():
                    torch.testing.assert_close(actual["state"][parameter][key], value)

    def test_reference_padding_covers_filter_and_velocity_support(self):
        cfg = copy.deepcopy(self.algorithm.cfg)
        cfg.reference_padding = 3
        with self.assertRaisesRegex(ValueError, "padding"):
            cfg.validate()

    def test_depth_training_rejects_legacy_dynamics_semantics(self):
        for key, value in (("algorithm_revision", 3), ("explicit_integration", True)):
            cfg = copy.deepcopy(self.algorithm.cfg)
            setattr(cfg, key, value)
            with self.assertRaisesRegex(ValueError, "revision 4"):
                module("learning.depth_algorithm").DepthSuperMimic(self.algorithm.math, cfg, self.algorithm.terrain)


if __name__ == "__main__":
    unittest.main()
