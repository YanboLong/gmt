r"""用途：
Depth policy full/split parity, pose-aware querying and latest-only publication.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_export.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import importlib.util
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
import torch
from test_supermimic import fixture
from whole_body_tracking.supermimic.mdp.depth_camera import DepthCameraCfg, LocalMapCfg
from whole_body_tracking.supermimic.learning.config import DepthSuperMimicCfg
from whole_body_tracking.supermimic.depth_exporter import TASK, export_depth_checkpoint, load_depth_actor
from whole_body_tracking.supermimic.mdp.depth_geometry import query_depth_map
from whole_body_tracking.supermimic.learning.depth_models import DepthMapRefiner, TerrainMotionPolicy


def checkpoint_fixture(path):
    math, base_cfg, _, _ = fixture()
    cfg = DepthSuperMimicCfg(
        **{**base_cfg.to_dict(), "world_only_iterations": 0}, terrain_hidden=(16,), perception_width=4
    )
    map_cfg = LocalMapCfg()
    actor = TerrainMotionPolicy(math, cfg, 2 * map_cfg.ny * map_cfg.nx).eval()
    perception = DepthMapRefiner(cfg.perception_width, cfg.perception_max_residual).eval()
    with torch.no_grad():
        # Avoid a vacuous parity test where the newly added terrain branch has
        # zero output weights and therefore cannot affect actions.
        actor.decoder[0].weight[:, -cfg.terrain_latent_dim :].normal_(0, 0.1)
        perception.net[-1].weight.normal_(0, 0.01)
        actor.obs_norm.update(torch.randn(32, 99) + 0.7)
        actor.goal_norm.update(torch.randn(32, 730) - 0.2)
    contract = dict(
        task=TASK,
        asset_hash=math.kinematics.asset_hash,
        joint_names=list(math.kinematics.joint_names),
        tracked_body_names=list(math.kinematics.body_names),
        step_dt=math.dt,
        reward_body_velocity=math.reward_body_velocity,
        perception=dict(
            camera=asdict(DepthCameraCfg()),
            map=asdict(map_cfg),
            kind="projected_depth_height_map",
            height_convention="ground_z-minus-map_origin_z",
            map_channels=["height", "known"],
            map_memory="latest camera frame; no simulator-pose fusion",
        ),
    )
    payload = dict(
        format_version=2,
        config=cfg.to_dict(),
        iteration=10,
        contract=contract,
        algorithm=dict(actor=actor.state_dict(), perception=perception.state_dict()),
    )
    torch.save(payload, path)
    return payload, actor, perception


class DepthExportTests(unittest.TestCase):
    def test_real_checkpoint_full_and_split_match_policy_with_nonidentity_query_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "model_10.pt"
            payload, actor, perception = checkpoint_fixture(checkpoint)
            rng = torch.get_rng_state().clone()
            loaded, _, _, _ = load_depth_actor(checkpoint)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            self.assertEqual(loaded["iteration"], 10)
            manifest = export_depth_checkpoint(checkpoint)
            self.assertEqual(set(manifest["models"]), {"full", "encoder", "depth_encoder", "decoder"})
            self.assertFalse(manifest["preprocessing"]["included_in_onnx"])
            self.assertLess(manifest["split_max_abs_error"], 2e-5)
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            sessions = {
                role: ort.InferenceSession(str(directory / "exported" / spec["file"]), options)
                for role, spec in manifest["models"].items()
            }
            for offset in (0.0, 0.17, -0.13):
                history, goal = torch.randn(1, 990), torch.randn(1, 730)
                projected_map = torch.zeros(1, 2, 15, 21)
                projected_map[:, 0] = torch.linspace(-1.0, -0.8, 21)[None, None]
                projected_map[:, 1, :, :17] = 1
                projected_map[:, 0] *= projected_map[:, 1]
                query = torch.tensor([[offset, 0.03, 0.04, 0.0, 0.0, np.sin(offset / 2), np.cos(offset / 2)]])
                query = query.float()
                inputs = dict(
                    proprio_flat=history.numpy(),
                    cmd_flat=goal.numpy(),
                    projected_map=projected_map.numpy(),
                    query_pose=query.numpy(),
                )
                full = sessions["full"].run(None, inputs)[0]
                motion = sessions["encoder"].run(None, {"cmd_flat": inputs["cmd_flat"]})[0]
                terrain = sessions["depth_encoder"].run(
                    None, {key: inputs[key] for key in ("projected_map", "query_pose")}
                )[0]
                split = sessions["decoder"].run(
                    None, dict(proprio_flat=inputs["proprio_flat"], motion_token=motion, terrain_token=terrain)
                )[0]
                with torch.no_grad():
                    terrain_input = query_depth_map(
                        perception(projected_map), torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]), query
                    ).flatten(1)
                    expected = actor(history.reshape(1, 10, 99), goal, terrain_input).numpy()
                np.testing.assert_allclose(full, expected, rtol=2e-4, atol=2e-5)
                np.testing.assert_allclose(split, expected, rtol=2e-4, atol=2e-5)
            # Every graph can pass the repository's RKNN contract preparation;
            # this validates interfaces and does not claim Toolkit conversion.
            converter_path = Path(__file__).resolve().parents[1] / "tools/convert_onnx_to_rknn.py"
            spec = importlib.util.spec_from_file_location("depth_export_converter", converter_path)
            converter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(converter)
            for role, model in manifest["models"].items():
                converter.prepare(directory / "exported" / model["file"], directory / f"prepared_{role}.onnx")
            self.assertEqual(payload["contract"]["perception"], manifest["contract"]["perception"])

    def test_latest_names_and_failed_bundle_leave_previous_exports_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "model_10.pt"
            payload, _, _ = checkpoint_fixture(checkpoint)
            output = directory / "exported"
            output.mkdir()
            (output / "manual.onnx").write_bytes(b"unrelated")
            (output / "model_1.onnx").write_bytes(b"legacy")
            (output / "model_1.manifest.json").write_text(json.dumps({"contract": {"task": TASK}}))
            export_depth_checkpoint(checkpoint)
            self.assertFalse((output / "model_1.onnx").exists())
            checkpoint2 = directory / "model_20.pt"
            payload["iteration"] = 20
            torch.save(payload, checkpoint2)
            export_depth_checkpoint(checkpoint2)
            self.assertEqual(len(list(output.glob("*.onnx"))), 5)
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(json.loads((output / "policy.manifest.json").read_text())["iteration"], 20)
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            from whole_body_tracking.supermimic import depth_exporter

            original = depth_exporter._export_graph
            calls = 0

            def fail_second(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("simulated second-graph validation failure")
                return original(*args, **kwargs)

            with (
                patch.object(depth_exporter, "_export_graph", side_effect=fail_second),
                self.assertRaisesRegex(RuntimeError, "second-graph"),
            ):
                export_depth_checkpoint(checkpoint2)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})

    def test_wrong_task_or_height_convention_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            payload, _, _ = checkpoint_fixture(checkpoint)
            payload["contract"]["perception"]["height_convention"] = "absolute_z"
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "signed-height"):
                load_depth_actor(checkpoint)
            payload["contract"]["task"] = "Tracking-Flat-A3U-SuperMimic-v0"
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "requires task"):
                load_depth_actor(checkpoint)

    def test_historical_or_unspecified_camera_map_memory_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            payload, _, _ = checkpoint_fixture(checkpoint)
            for memory in (None, "fused historical observations"):
                payload["contract"]["perception"]["map_memory"] = memory
                torch.save(payload, checkpoint)
                with self.assertRaisesRegex(ValueError, "map_memory"):
                    load_depth_actor(checkpoint)


if __name__ == "__main__":
    unittest.main()
