r"""用途：
Standard player dispatch and sensor-only actor playback parity.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_inference.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import argparse
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from test_supermimic_depth_algorithm import fixture, module


class DepthInferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(49)
        self.algorithm, self.replay, self.bank = fixture()
        self.seed = self.replay.seeds(2, self.algorithm.cfg.history_length, "cpu")
        self.reference, _ = self.algorithm.raw_references(
            self.bank, self.seed["motion"], self.seed["frame"], 4, self.seed["reference_origin"]
        )

    def player(self):
        return module("depth_inference").DepthPlaybackPolicy(
            self.algorithm.math, self.algorithm.cfg, self.algorithm.actor, self.algorithm.perception, 2, 0.02
        )

    def test_playback_matches_training_actor_preprocessing_without_world_model(self):
        player = self.player()
        action = player(
            self.seed["state"],
            self.seed["context"],
            self.reference,
            self.seed["depth_map"],
            torch.zeros(2, dtype=torch.long),
        )
        observed = self.algorithm.camera_features(self.seed["depth_map"], self.seed["query_pose"])
        goal = self.algorithm.math.goal(self.reference[:, 0], self.reference[:, 1:])
        expected = self.algorithm.actor(player.history.value, goal, observed)
        torch.testing.assert_close(action, expected, rtol=0, atol=0)
        torch.testing.assert_close(player.observed_features, observed, rtol=0, atol=0)
        self.assertFalse(hasattr(player, "world"))
        self.assertFalse(hasattr(player, "terrain"))

    def test_simulator_position_velocity_and_gt_changes_cannot_change_playback_action(self):
        baseline, changed = self.player(), self.player()
        for step in range(2):
            state = self.seed["state"].clone()
            q, dq, _, _ = self.algorithm.math.layout.unpack(state)
            q += 0.01 * step
            dq += 0.02 * step
            corrupted = state.clone()
            _, _, root, _ = self.algorithm.math.layout.unpack(corrupted)
            root[:, :3] = torch.nan
            root[:, 7:10] = torch.nan
            frame = torch.zeros(2, dtype=torch.long)  # The same camera frame needs FK/IMU odometry on step 2.
            first = baseline(state, self.seed["context"], self.reference, self.seed["depth_map"], frame)
            self.algorithm.terrain.heights.add_(0.5)
            second = changed(corrupted, self.seed["context"], self.reference, self.seed["depth_map"], frame)
            torch.testing.assert_close(second, first, rtol=0, atol=0)
            torch.testing.assert_close(changed.query_pose, baseline.query_pose, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(second).all())

    def test_episode_reset_restarts_history_and_camera_odometry(self):
        player = self.player()
        frame = torch.zeros(2, dtype=torch.long)
        player(self.seed["state"], self.seed["context"], self.reference, self.seed["depth_map"], frame)
        changed = self.seed["state"].clone()
        changed[:, :29] += 0.1
        player(
            changed, self.seed["context"], self.reference, self.seed["depth_map"], frame, torch.tensor([True, False])
        )
        current = self.algorithm.math.observation(changed, self.seed["context"], self.reference[:, 0])
        torch.testing.assert_close(player.history.value[0], current[0].expand(self.algorithm.cfg.history_length, -1))
        torch.testing.assert_close(player.query_pose[0, :3], torch.zeros(3))
        self.assertFalse(torch.equal(player.history.value[1, 0], player.history.value[1, -1]))


class PlayerDispatchTests(unittest.TestCase):
    def test_reference_contract_restores_saved_geometry_and_rejects_override(self):
        motion = SimpleNamespace(terrain_ik_iterations=12, terrain_ik_chunk_size=512, reference_padding=4)
        env = SimpleNamespace(commands=SimpleNamespace(motion=motion), terrain_boundary_margin=1.1)
        agent = SimpleNamespace(reference_padding=5)
        contract = {
            "ik_iterations": 6,
            "ik_chunk_size": 32,
            "padding": 5,
            "boundary_margin": 1.5,
            "velocity": "source velocity plus central difference of terrain correction",
        }
        restore = module("depth_inference").restore_reference_contract
        restore(env, agent, contract)
        self.assertEqual(motion.terrain_ik_iterations, 6)
        self.assertEqual(motion.terrain_ik_chunk_size, 32)
        self.assertEqual(motion.reference_padding, 5)
        self.assertEqual(env.terrain_boundary_margin, 1.5)
        motion.terrain_ik_iterations = 2
        with self.assertRaisesRegex(ValueError, "terrain_ik_iterations differs"):
            restore(env, agent, contract, ["env.commands.motion.terrain_ik_iterations=2"])
        with self.assertRaisesRegex(ValueError, "missing"):
            restore(env, agent, None)

    def test_camera_geometry_aggregation_uses_fresh_sample_counts(self):
        merge = module("depth_inference").merge_camera_geometry
        total = {"terrain_map_shape_yx": [81, 81]}
        for count, value in ((2, 0.1), (6, 0.3)):
            merge(
                total,
                {
                    "camera_geometry_samples": count,
                    "camera_position_error_mean_m": value,
                    "camera_position_error_max_m": value + 0.1,
                    "camera_orientation_error_mean_rad": value,
                    "camera_orientation_error_max_rad": value + 0.2,
                },
            )
        merge(total, {})
        self.assertEqual(total["camera_geometry_samples"], 8)
        self.assertAlmostEqual(total["camera_position_error_mean_m"], 0.25)
        self.assertAlmostEqual(total["camera_orientation_error_mean_rad"], 0.25)
        self.assertAlmostEqual(total["camera_position_error_max_m"], 0.4)
        self.assertEqual(total["terrain_map_shape_yx"], [81, 81])

    def test_common_player_routes_both_supermimic_tasks_without_consuming_overrides(self):
        source = Path(__file__).resolve().parents[1] / "scripts/rsl_rl/play.py"
        tree = ast.parse(source.read_text())
        node = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_dispatch_supermimic"
        )
        compiled = compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec")
        for task in ("Tracking-Flat-A3U-SuperMimic-v0", "Tracking-Terrain-A3U-SuperMimic-v0", "Tracking-PPO-Test-v0"):
            argv = [
                str(source),
                "--task",
                task,
                "--checkpoint",
                "model.pt",
                "--eval_steps",
                "3",
                "env.scene.num_envs=2",
            ]
            execute = Mock()
            namespace = {
                "argparse": argparse,
                "Path": Path,
                "__file__": str(source),
                "sys": SimpleNamespace(argv=argv, executable="python"),
                "os": SimpleNamespace(execv=execute),
            }
            exec(compiled, namespace)
            namespace["_dispatch_supermimic"]()
            if "SuperMimic" in task:
                execute.assert_called_once_with(
                    "python", ["python", str(source.parents[1] / "supermimic/play.py"), *argv[1:]]
                )
            else:
                execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
