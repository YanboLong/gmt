r"""用途：
Pre-reset attribution, compact logging, and validated latest full/split exports.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_logging_export.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import torch
from test_supermimic import fixture
from whole_body_tracking.supermimic.learning.config import SuperMimicCfg
from whole_body_tracking.supermimic.diagnostics import MotionStatistics, format_metrics
from whole_body_tracking.supermimic.exporter import export_checkpoint
from whole_body_tracking.supermimic.learning.models import MotionPolicy
from whole_body_tracking.supermimic.learning.sampling import ReturnSampler


def tracking(body, root=None):
    return dict(
        error_body_pos=torch.tensor(body),
        error_anchor_xy=torch.tensor(root or body),
        error_joint_pos_rms=torch.tensor(body) / 2,
    )


class MotionLoggingTests(unittest.TestCase):
    def test_terminal_errors_belong_to_previous_motion_and_episode_length_crosses_windows(self):
        stats = MotionStatistics(["data/a.npz", "data/b.npz", "data/unseen.npz"], 2, "cpu")
        sampler = ReturnSampler(torch.tensor([51, 101, 151]), 50)
        false = torch.tensor([False, False])
        stats.update(torch.tensor([0, 1]), false, false, tracking([0.1, 0.2]))
        rows = stats.snapshot(sampler, 0.02)
        self.assertEqual([row["file"] for row in rows], ["b.npz", "a.npz"])
        self.assertIsNone(rows[0]["failure_rate"])
        stats.update(
            torch.tensor([0, 1]), torch.tensor([True, False]), torch.tensor([False, True]), tracking([0.5, 0.2])
        )
        rows = {row["file"]: row for row in stats.snapshot(sampler, 0.02)}
        self.assertAlmostEqual(rows["a.npz"]["mpjpe_mm"], 180, places=4)
        self.assertEqual(rows["a.npz"]["failure_rate"], 1)
        self.assertEqual(rows["b.npz"]["failure_rate"], 0)
        self.assertAlmostEqual(rows["a.npz"]["episode_s"], 0.04)
        self.assertEqual(rows["a.npz"]["observed_steps"], 2)
        # Auto-reset swapped the new motion; failure must not move with it.
        stats.update(torch.tensor([1, 0]), false, false, tracking([0.2, 0.1]))
        saved = stats.state_dict()
        resumed = MotionStatistics(stats.files, 2, "cpu")
        resumed.load_state_dict(saved)
        torch.testing.assert_close(resumed.pending, stats.pending)
        self.assertEqual(resumed.episode_lengths.sum(), 0)
        self.assertEqual(resumed.steps, 3)

    def test_prints_100_ranked_full_names_and_saves_all_observed_clips(self):
        files = [f"data/source/{i:03d}_a_very_long_motion_filename_that_must_not_be_truncated.npz" for i in range(105)]
        stats = MotionStatistics(files, 105, "cpu")
        sampler = ReturnSampler(torch.full((105,), 100), 50)
        false = torch.zeros(105, dtype=torch.bool)
        stats.update(torch.arange(105), false, ~false, tracking([i / 1000 for i in range(105)]))
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as output:
            stats.report(sampler, 0.02, directory, 80)
            text = output.getvalue()
            table = [line for line in text.splitlines() if line[:3].strip().isdigit()]
            self.assertEqual(len(table), 100)
            self.assertIn(Path(files[104]).name, table[0])
            self.assertIn(Path(files[5]).name, table[-1])
            self.assertNotIn(Path(files[0]).name, text)
            self.assertEqual(len((Path(directory) / "motion_stats.csv").read_text().splitlines()), 106)

    def test_empty_report_does_not_invent_statistics(self):
        stats = MotionStatistics(["a.npz"], 1, "cpu")
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as output:
            stats.report(ReturnSampler(torch.tensor([3]), 50), 0.02, directory, 1)
            self.assertIn("Worst 0 / 0", output.getvalue())

    def test_reward_and_termination_groups_pack_three_metrics_per_line(self):
        cfg = SuperMimicCfg()
        metrics = dict(
            phase="world_warmup",
            env_steps_per_s=100,
            mean_reward=12,
            mean_episode_length=150,
            mean_step_reward=0.08,
            **{
                "episode_reward/a": 1,
                "episode_reward/b": 2,
                "episode_reward/c": 3,
                "termination/fallen": 0.5,
                "termination/root_height": 0.5,
                "termination/root_tilt": 0.0,
            },
        )
        tags = {key: key for key in metrics}
        text = format_metrics(30, cfg, metrics, tags)
        self.assertIn("actor/critic start at 501", text)
        lines = text.splitlines()
        rewards = lines[lines.index("[Episode_Reward]") + 1]
        self.assertIn("a: 1", rewards)
        self.assertIn("b: 2", rewards)
        self.assertIn("c: 3", rewards)
        self.assertEqual(rewards.count(" | "), 2)
        self.assertIn("Mean reward: 12", text)
        self.assertIn("Mean step reward: 0.08", text)


class SplitExportTests(unittest.TestCase):
    def test_latest_bundle_parity_retention_and_failure_preserves_previous_set(self):
        math, cfg, _, _ = fixture()
        actor = MotionPolicy(math, cfg).eval()
        actor.obs_norm.update(torch.randn(32, 99) + 0.7)
        actor.goal_norm.update(torch.randn(32, 730) - 0.2)
        payload = dict(config=cfg.to_dict(), iteration=10, contract={"task": "Tracking-Flat-A3U-SuperMimic-v0"})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("whole_body_tracking.supermimic.exporter.load_actor", return_value=(payload, actor, math)),
        ):
            directory = Path(directory)
            checkpoint = directory / "model_10.pt"
            checkpoint.write_bytes(b"committed checkpoint")
            out = directory / "exported"
            out.mkdir()
            (out / "model_1.onnx").write_bytes(b"old numbered export")
            (out / "model_1.manifest.json").write_text(json.dumps({"contract": payload["contract"]}))
            (out / "manual.onnx").write_bytes(b"manual model")
            first = export_checkpoint(checkpoint)
            self.assertEqual(set(first["models"]), {"full", "encoder", "decoder"})
            self.assertLess(first["split_max_abs_error"], 2e-5)
            self.assertFalse((out / "model_1.onnx").exists())
            self.assertFalse((out / "model_1.manifest.json").exists())
            self.assertTrue((out / "manual.onnx").exists())
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            models = {
                role: ort.InferenceSession(str(out / info["file"]), options) for role, info in first["models"].items()
            }
            for _ in range(4):
                history, goal = torch.randn(1, 990), torch.randn(1, 730)
                token = models["encoder"].run(None, {"cmd_flat": goal.numpy()})[0]
                split = models["decoder"].run(None, {"proprio_flat": history.numpy(), "motion_token": token})[0]
                full = models["full"].run(None, {"observations": torch.cat((history, goal), 1).numpy()})[0]
                with torch.no_grad():
                    expected = actor(history.reshape(1, 10, 99), goal).numpy()
                np.testing.assert_allclose(split, expected, rtol=2e-4, atol=2e-5)
                np.testing.assert_allclose(full, split, rtol=2e-4, atol=2e-5)
            # A new checkpoint replaces the same files and changes the provenance.
            checkpoint2 = directory / "model_20.pt"
            checkpoint2.write_bytes(b"next checkpoint")
            payload["iteration"] = 20
            export_checkpoint(checkpoint2)
            self.assertTrue(checkpoint.exists())
            self.assertEqual(len(list(out.glob("*.onnx"))), 4)  # three latest graphs + unrelated manual file
            self.assertEqual(json.loads((out / "policy.manifest.json").read_text())["iteration"], 20)
            before = {path.name: path.read_bytes() for path in out.iterdir()}
            from whole_body_tracking.supermimic import exporter

            original = exporter._export_graph

            def fail_decoder(model, path, *args):
                if "decoder" in path.name:
                    raise ValueError("decoder validation failed")
                return original(model, path, *args)

            with (
                patch.object(exporter, "_export_graph", side_effect=fail_decoder),
                self.assertRaisesRegex(ValueError, "decoder validation failed"),
            ):
                export_checkpoint(checkpoint2)
            self.assertEqual({path.name: path.read_bytes() for path in out.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
