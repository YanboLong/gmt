r"""用途：
Perception masks, terrain conditioning, and differentiable model interfaces.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_models.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import unittest

import torch
from test_supermimic import fixture
from whole_body_tracking.supermimic.learning.depth_models import (
    DepthMapRefiner,
    TerrainCritic,
    TerrainMotionPolicy,
    TerrainWorldModel,
    masked_map_loss,
)
from whole_body_tracking.supermimic.learning.models import Critic, MotionPolicy, WorldModel, frozen


class DepthModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.math, self.cfg, self.bank, self.seed = fixture()
        self.goal = self.math.goal(self.seed["state"], self.seed["state"][:, None].expand(-1, 10, -1))
        self.terrain = torch.randn(2, 18)

    def test_refiner_preserves_metric_identity_and_never_fills_unobserved_cells(self):
        refiner = DepthMapRefiner(width=4)
        projected = torch.randn(2, 2, 5, 7)
        projected[:, 1] = torch.rand(2, 5, 7) > 0.5
        projected[:, 0, 0, 0] = torch.nan
        predicted = refiner(projected)
        known = (projected[:, 1] > 0) & torch.isfinite(projected[:, 0])
        torch.testing.assert_close(predicted[:, 0][known], projected[:, 0][known])
        self.assertEqual(predicted[:, 0][~known].abs().sum(), 0)
        torch.testing.assert_close(predicted[:, 1], known.float())
        self.assertTrue(torch.isfinite(predicted).all())
        # Even a trained residual cannot create terrain knowledge in a blind area.
        with torch.no_grad():
            refiner.net[-1].bias.fill_(100)
        changed = refiner(projected)
        self.assertEqual(changed[:, 0][~known].abs().sum(), 0)
        self.assertTrue(((changed[:, 0] - predicted[:, 0]).abs() <= 0.050001).all())
        torch.testing.assert_close(changed[:, 1], predicted[:, 1])

    def test_map_supervision_ignores_blind_and_invalid_labels_and_has_zero_empty_loss(self):
        prediction = torch.zeros(1, 2, 2, 3)
        prediction[:, 1, 0, :2] = 1
        prediction.requires_grad_()
        target = torch.full((1, 2, 3), 100.0)
        target[:, 0, :2] = torch.tensor([0.1, torch.nan])
        loss = masked_map_loss(prediction, target)
        self.assertAlmostEqual(loss.item(), 0.01, places=6)
        loss.backward()
        self.assertAlmostEqual(prediction.grad[0, 0, 0, 0].item(), -0.2, places=6)
        self.assertEqual(prediction.grad[:, 0, 1].abs().sum(), 0)
        self.assertTrue(torch.isfinite(prediction.grad).all())
        empty = prediction.detach().clone().requires_grad_()
        zero = masked_map_loss(empty, target, torch.zeros_like(target))
        zero.backward()
        self.assertEqual(zero.item(), 0)
        self.assertEqual(empty.grad.abs().sum(), 0)

    def test_online_map_optimizer_reduces_observed_height_error(self):
        refiner = DepthMapRefiner(width=4)
        optimizer = torch.optim.Adam(refiner.parameters(), lr=0.01)
        projected = torch.ones(2, 2, 5, 7)
        projected[:, 0] *= 0.1
        target = torch.full((2, 5, 7), 0.08)
        before = masked_map_loss(refiner(projected), target).item()
        for _ in range(10):
            loss = masked_map_loss(refiner(projected), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        self.assertLess(masked_map_loss(refiner(projected), target).item(), before / 2)

    def test_new_terrain_branches_initially_preserve_flat_network_behavior(self):
        state, context = self.seed["state"], self.seed["context"]
        action = torch.randn(2, 29)
        for cls, base_cls in (
            (TerrainWorldModel, WorldModel),
            (TerrainMotionPolicy, MotionPolicy),
            (TerrainCritic, Critic),
        ):
            torch.manual_seed(13)
            base = base_cls(self.math, self.cfg)
            torch.manual_seed(13)
            terrain = cls(self.math, self.cfg, self.terrain.shape[-1])
            if cls is TerrainWorldModel:
                torch.testing.assert_close(terrain(state, action, context, self.terrain), base(state, action, context))
                terrain.observe(state, action, context, state, self.terrain)
                torch.testing.assert_close(terrain.input_norm.mean[-18:], self.terrain.mean(0))
            elif cls is TerrainMotionPolicy:
                torch.testing.assert_close(
                    terrain(self.seed["history"], self.goal, self.terrain), base(self.seed["history"], self.goal)
                )
            else:
                features = self.math.critic_features(state, state, self.goal, context)
                torch.testing.assert_close(terrain(features, self.terrain), base(features))
                torch.testing.assert_close(terrain(torch.cat((features, self.terrain), -1)), base(features))

    def test_frozen_dynamics_retains_action_and_terrain_gradient(self):
        world = TerrainWorldModel(self.math, self.cfg, self.terrain.shape[-1])
        with torch.no_grad():
            world.dynamics[0].weight[:, -18:].normal_(std=0.1)
            world.dynamics[-1].weight.normal_(std=0.1)
        action = torch.randn(2, 29, requires_grad=True)
        terrain = self.terrain.clone().requires_grad_()
        with frozen(world):
            predicted = world(self.seed["state"], action, self.seed["context"], terrain)
            predicted[:, : self.math.layout.physical_dim].square().sum().backward()
        self.assertGreater(action.grad.abs().sum().item(), 0)
        self.assertGreater(terrain.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(action.grad).all() and torch.isfinite(terrain.grad).all())
        self.assertTrue(all(p.grad is None for p in world.parameters()))

    def test_actor_can_learn_to_use_camera_features_and_roundtrips_checkpoint(self):
        actor = TerrainMotionPolicy(self.math, self.cfg, self.terrain.shape[-1])
        action = actor(self.seed["history"], self.goal, self.terrain)
        action.sum().backward()
        terrain_width = actor.terrain_encoder[-1].out_features
        self.assertGreater(actor.decoder[0].weight.grad[:, -terrain_width:].abs().sum().item(), 0)
        # Once the new input weights update, camera features affect policy output.
        with torch.no_grad():
            actor.decoder[0].weight[:, -terrain_width:].normal_(std=0.1)
        varied = actor(self.seed["history"], self.goal, self.terrain + 1)
        original = actor(self.seed["history"], self.goal, self.terrain)
        self.assertGreater((varied - original).abs().max().item(), 1e-7)
        restored = TerrainMotionPolicy(self.math, self.cfg, self.terrain.shape[-1])
        restored.load_state_dict(copy.deepcopy(actor.state_dict()))
        torch.testing.assert_close(restored(self.seed["history"], self.goal, self.terrain), original)


if __name__ == "__main__":
    unittest.main()
