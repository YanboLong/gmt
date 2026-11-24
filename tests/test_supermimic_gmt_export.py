r"""用途：
GMT FSQ policy exports keep their own protocol and match full/split inference.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_gmt_export.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import onnxruntime as ort
import torch
from test_supermimic import fixture
from test_supermimic_gmt_contract import BODY_ORDER, NominalRobot
from whole_body_tracking.supermimic.mdp.depth_camera import DepthCameraCfg, LocalMapCfg
from whole_body_tracking.supermimic.depth_exporter import export_depth_checkpoint, load_depth_actor
from whole_body_tracking.supermimic.mdp.depth_geometry import query_depth_map
from whole_body_tracking.supermimic.learning.depth_models import DepthMapRefiner
from whole_body_tracking.supermimic.exporter import export_checkpoint, load_actor
from whole_body_tracking.supermimic.learning.gmt_algorithm import GmtDepthSuperMimic, GmtSuperMimic
from whole_body_tracking.supermimic.learning.config import GmtDepthSuperMimicCfg, GmtSuperMimicCfg
from whole_body_tracking.supermimic.protocol import snapshot_nominal_robot
from whole_body_tracking.supermimic.learning.gmt_models import GmtMotionPolicy, GmtTerrainMotionPolicy
from whole_body_tracking.supermimic.gmt_runner import gmt_robot_contract
from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.protocol import GMT_DEPTH_TASK, GMT_FLAT_TASK
from whole_body_tracking.supermimic.runner import SuperMimicRunner
from whole_body_tracking.supermimic.mdp.terrain import TerrainMap


def checkpoint_fixture(path, *, depth=False):
    """Real policy state, asset identity and runner contract without launching Isaac."""
    old_math, _, _, _ = fixture()
    math = GmtTrackingMath(
        GmtStateLayout(), old_math.default_q, old_math.lower, old_math.upper, kinematics=old_math.kinematics
    )
    kwargs = dict(
        world_hidden=(32, 32),
        encoder_hidden=(32,),
        decoder_hidden=(32,),
        critic_hidden=(32,),
        compile_kernels=False,
        amp_dtype="none",
    )
    cfg = (
        GmtDepthSuperMimicCfg(**kwargs, terrain_hidden=(16,), perception_width=4)
        if depth
        else GmtSuperMimicCfg(**kwargs)
    )
    cfg.validate()
    map_cfg = LocalMapCfg()
    actor = (
        GmtTerrainMotionPolicy(math, cfg, 2 * map_cfg.ny * map_cfg.nx) if depth else GmtMotionPolicy(math, cfg)
    ).eval()
    perception = DepthMapRefiner(cfg.perception_width, cfg.perception_max_residual).eval() if depth else None
    with torch.no_grad():
        actor.obs_norm.update(torch.randn(32, 93) + 0.7)
        actor.goal_norm.update(torch.randn(32, 640) - 0.2)
        if depth:
            # The new terrain branch starts with zero weights; make this test
            # sensitive to terrain rather than proving a disconnected branch.
            actor.decoder[0].weight[:, -cfg.terrain_latent_dim :].normal_(0, 0.1)
            perception.net[-1].weight.normal_(0, 0.01)
    env = SimpleNamespace(
        cfg=SimpleNamespace(depth_camera_profile="d415") if depth else SimpleNamespace(),
        scene={"robot": SimpleNamespace(joint_names=math.kinematics.joint_names)},
        command_manager=SimpleNamespace(
            get_term=lambda _: SimpleNamespace(
                cfg=SimpleNamespace(body_names=math.kinematics.body_names, reference_velocity="auto")
            )
        ),
        action_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(_scale=torch.ones(1, 29))),
        supermimic_math=math,
        gmt_nominal_robot_contract=snapshot_nominal_robot(NominalRobot(), BODY_ORDER),
        step_dt=math.dt,
    )
    contract = gmt_robot_contract(env)
    algorithm = dict(actor=actor.state_dict())
    if depth:
        contract["perception"] = dict(
            camera=asdict(DepthCameraCfg()),
            map=asdict(map_cfg),
            kind="projected_depth_height_map",
            height_convention="ground_z-minus-map_origin_z",
            map_channels=["height", "known"],
            map_memory="latest camera frame; no simulator-pose fusion",
        )
        algorithm["perception"] = perception.state_dict()
    payload = dict(format_version=2, config=cfg.to_dict(), iteration=10, contract=contract, algorithm=algorithm)
    torch.save(payload, path)
    return payload, actor, perception


def sessions_for(directory, manifest):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return {
        role: ort.InferenceSession(str(directory / model["file"]), options, providers=["CPUExecutionProvider"])
        for role, model in manifest["models"].items()
    }


class GmtExportTests(unittest.TestCase):
    def assert_manifest(self, manifest, payload, *, depth):
        self.assertEqual(manifest["contract"], payload["contract"])
        contract = manifest["contract"]
        self.assertEqual(contract["task"], GMT_DEPTH_TASK if depth else GMT_FLAT_TASK)
        self.assertEqual(contract["protocol"], "supermimic_gmt_v1")
        self.assertEqual(contract["observation_dim"], 93)
        self.assertEqual(contract["goal_frame_dim"], 64)
        self.assertEqual(contract["root_body"], "pelvis_link")
        self.assertEqual(contract["tracking_anchor"], "torso_Link")
        self.assertEqual(contract["reference_window"], "t..t+K-1")
        self.assertEqual(contract["motion_token"], dict(kind="FSQ", tokens=2, dimensions=20, levels=9))
        self.assertEqual(contract["context_schema"]["size"], 121)
        self.assertEqual(manifest["models"]["encoder"]["inputs"], {"cmd_flat": [1, 640]})
        self.assertEqual(manifest["models"]["encoder"]["output_shape"], [1, 40])
        decoder_inputs = {"proprio_flat": [1, 930], "motion_token": [1, 40]}
        if depth:
            decoder_inputs["terrain_token"] = [1, 32]
            self.assertEqual(manifest["input_shapes"], [[1, 930], [1, 640], [1, 2, 15, 21], [1, 7]])
            self.assertEqual(manifest["models"]["depth_encoder"]["output_shape"], [1, 32])
            self.assertFalse(manifest["preprocessing"]["included_in_onnx"])
        else:
            self.assertEqual(manifest["input_shape"], [1, 1570])
        self.assertEqual(manifest["models"]["decoder"]["inputs"], decoder_inputs)
        self.assertEqual(manifest["output_shape"], [1, 29])
        self.assertLess(manifest["split_max_abs_error"], 2e-5)

    def assert_fsq(self, token):
        self.assertEqual(token.shape, (1, 40))
        self.assertTrue(np.isfinite(token).all())
        self.assertTrue((np.abs(token) <= 1).all())
        np.testing.assert_allclose(token * 4, np.round(token * 4), atol=1e-6, rtol=0)

    def test_flat_full_split_fsq_parity_dimensions_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = directory / "model_10.pt"
            payload, actor, _ = checkpoint_fixture(checkpoint)
            rng = torch.get_rng_state().clone()
            _, loaded, _ = load_actor(checkpoint)
            self.assertIsInstance(loaded, GmtMotionPolicy)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            manifest = export_checkpoint(checkpoint)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            self.assert_manifest(manifest, payload, depth=False)
            self.assertEqual(set(manifest["models"]), {"full", "encoder", "decoder"})
            sessions = sessions_for(directory / "exported", manifest)
            for scale in (0.0, 0.3, 2.0):
                history, goal = torch.randn(1, 930) * scale, torch.randn(1, 640) * scale
                with torch.no_grad():
                    expected = actor(history.reshape(1, 10, 93), goal).numpy()
                    expected_token = actor.encode_motion(goal).numpy()
                full = sessions["full"].run(None, {"observations": torch.cat((history, goal), -1).numpy()})[0]
                token = sessions["encoder"].run(None, {"cmd_flat": goal.numpy()})[0]
                self.assert_fsq(token)
                np.testing.assert_allclose(token, expected_token, atol=1e-6, rtol=0)
                split = sessions["decoder"].run(None, {"proprio_flat": history.numpy(), "motion_token": token})[0]
                np.testing.assert_allclose(full, expected, atol=2e-5, rtol=2e-4)
                np.testing.assert_allclose(split, expected, atol=2e-5, rtol=2e-4)

    def test_depth_full_split_fsq_and_query_pose_parity_dimensions_and_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = directory / "model_10.pt"
            payload, actor, perception = checkpoint_fixture(checkpoint, depth=True)
            rng = torch.get_rng_state().clone()
            _, loaded, _, _ = load_depth_actor(checkpoint)
            self.assertIsInstance(loaded, GmtTerrainMotionPolicy)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            manifest = export_depth_checkpoint(checkpoint)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            self.assert_manifest(manifest, payload, depth=True)
            self.assertEqual(set(manifest["models"]), {"full", "encoder", "depth_encoder", "decoder"})
            sessions = sessions_for(directory / "exported", manifest)
            history, goal = torch.randn(1, 930), torch.randn(1, 640)
            actions = []
            for offset in (0.0, 0.17, -0.13):
                projected_map = torch.zeros(1, 2, 15, 21)
                projected_map[:, 0] = torch.linspace(-1.0, -0.8, 21)[None, None]
                projected_map[:, 1, :, :17] = 1
                projected_map[:, 0] *= projected_map[:, 1]
                query = torch.tensor([[offset, 0.03, 0.04, 0.0, 0.0, np.sin(offset / 2), np.cos(offset / 2)]]).float()
                inputs = dict(
                    proprio_flat=history.numpy(),
                    cmd_flat=goal.numpy(),
                    projected_map=projected_map.numpy(),
                    query_pose=query.numpy(),
                )
                full = sessions["full"].run(None, inputs)[0]
                token = sessions["encoder"].run(None, {"cmd_flat": goal.numpy()})[0]
                self.assert_fsq(token)
                terrain = sessions["depth_encoder"].run(None, {k: inputs[k] for k in ("projected_map", "query_pose")})[
                    0
                ]
                split = sessions["decoder"].run(
                    None, dict(proprio_flat=history.numpy(), motion_token=token, terrain_token=terrain)
                )[0]
                with torch.no_grad():
                    terrain_input = query_depth_map(
                        perception(projected_map), torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]), query
                    ).flatten(1)
                    expected = actor(history.reshape(1, 10, 93), goal, terrain_input).numpy()
                    expected_token = actor.encode_motion(goal).numpy()
                np.testing.assert_allclose(token, expected_token, atol=1e-6, rtol=0)
                np.testing.assert_allclose(full, expected, atol=2e-5, rtol=2e-4)
                np.testing.assert_allclose(split, expected, atol=2e-5, rtol=2e-4)
                actions.append(full)
            self.assertGreater(float(np.max(np.abs(actions[0] - actions[1]))), 1e-5)

    def test_latest_only_and_failed_publication_preserve_complete_bundle(self):
        from whole_body_tracking.supermimic import depth_exporter, exporter

        for depth in (False, True):
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                checkpoint = directory / "model_10.pt"
                payload, _, _ = checkpoint_fixture(checkpoint, depth=depth)
                publish = export_depth_checkpoint if depth else export_checkpoint
                module = depth_exporter if depth else exporter
                output = directory / "exported"
                output.mkdir()
                (output / "manual.onnx").write_bytes(b"unrelated")
                (output / "model_1.onnx").write_bytes(b"legacy")
                (output / "model_1.manifest.json").write_text(json.dumps({"contract": payload["contract"]}))
                publish(checkpoint)
                self.assertFalse((output / "model_1.onnx").exists())
                checkpoint2 = directory / "model_20.pt"
                payload["iteration"] = 20
                torch.save(payload, checkpoint2)
                publish(checkpoint2)
                self.assertTrue(checkpoint.exists())
                self.assertEqual(len(list(output.glob("*.onnx"))), 5 if depth else 4)
                self.assertEqual(json.loads((output / "policy.manifest.json").read_text())["iteration"], 20)
                before = {p.name: p.read_bytes() for p in output.iterdir()}
                original = module._export_graph
                calls = 0

                def fail_second(*args, _original=original, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("simulated second-graph validation failure")
                    return _original(*args, **kwargs)

                with (
                    patch.object(module, "_export_graph", side_effect=fail_second),
                    self.assertRaisesRegex(RuntimeError, "second-graph"),
                ):
                    publish(checkpoint2)
                self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})

    def test_loaders_reject_incompatible_gmt_configuration(self):
        for depth in (False, True):
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / "model.pt"
                payload, _, _ = checkpoint_fixture(checkpoint, depth=depth)
                payload["config"]["policy_protocol"] = "unrecognized_policy"
                torch.save(payload, checkpoint)
                loader = load_depth_actor if depth else load_actor
                with self.assertRaisesRegex(ValueError, "protocol"):
                    loader(checkpoint)

    def test_resume_rejects_protocol_dynamics_or_fsq_changes_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            payload, actor, _ = checkpoint_fixture(checkpoint)
            runner = object.__new__(SuperMimicRunner)
            runner.math, runner.cfg = actor.math, GmtSuperMimicCfg(**payload["config"])
            runner.algorithm = Mock()
            runner.contract = copy.deepcopy(payload["contract"])
            for key, value in (
                ("task", "Tracking-Flat-A3U-SuperMimic-v0"),
                ("protocol", "supermimic_v2"),
                ("context_schema", {"version": 0, "size": 33}),
                ("physics", {"use_mujoco_contacts": False}),
            ):
                with self.subTest(key=key):
                    changed = copy.deepcopy(payload)
                    changed["contract"][key] = value
                    torch.save(changed, checkpoint)
                    with self.assertRaisesRegex(ValueError, "contract mismatch"):
                        runner.load(checkpoint)
            for key, value in (("fsq_levels", 7), ("latent_dim", 32), ("policy_protocol", "other")):
                with self.subTest(key=key):
                    changed = copy.deepcopy(payload)
                    changed["config"][key] = value
                    torch.save(changed, checkpoint)
                    with self.assertRaisesRegex(ValueError, f"configuration mismatch: {key}"):
                        runner.load(checkpoint)
            runner.algorithm.load_state_dict.assert_not_called()

    def test_resume_restores_flat_and_depth_modules_optimizers_and_rng(self):
        for depth in (False, True):
            with self.subTest(depth=depth), tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / "model.pt"
                payload, actor, _ = checkpoint_fixture(checkpoint, depth=depth)
                cfg_type = GmtDepthSuperMimicCfg if depth else GmtSuperMimicCfg
                cfg = cfg_type(**payload["config"])
                terrain = TerrainMap(torch.zeros(1, 32, 32), [-1.0, -1.0], 0.1)

                algorithm_type = GmtDepthSuperMimic if depth else GmtSuperMimic
                algorithm_args = (actor.math, cfg, terrain) if depth else (actor.math, cfg)
                algorithm = algorithm_type(*algorithm_args)
                module_names = ("world", "actor", "critic", "perception") if depth else ("world", "actor", "critic")
                # Non-empty Adam moments prove that this is training resume,
                # rather than a policy-only weight initialization.
                for name in module_names:
                    optimizer = getattr(algorithm, name + "_optimizer")
                    for parameter in getattr(algorithm, name).parameters():
                        parameter.grad = torch.full_like(parameter, 0.01)
                    optimizer.step()
                rng = torch.get_rng_state().clone()
                payload.update(
                    algorithm=algorithm.state_dict(),
                    sim_steps=1234,
                    motion_files=["example.npz"],
                    motion_lengths=torch.tensor([50]),
                    motion_velocity_modes=["link_origin"],
                    sampler={"marker": 17},
                    motion_stats={"marker": 23},
                    torch_rng=rng,
                    cuda_rng=[],
                )
                torch.save(payload, checkpoint)
                runner = object.__new__(SuperMimicRunner)
                runner.math, runner.cfg = actor.math, copy.deepcopy(cfg)
                # The documented runtime-only overrides remain legal on resume.
                runner.cfg.max_iterations += 100
                runner.cfg.replay_device = "cpu"
                runner.algorithm = algorithm_type(*algorithm_args)
                runner.contract = copy.deepcopy(payload["contract"])
                runner.command = SimpleNamespace(
                    motion_files=["example.npz"], motion_lengths=torch.tensor([50]), return_sampler=Mock()
                )
                runner.bank = SimpleNamespace(velocity_modes=["link_origin"])
                runner.motion_stats = Mock()
                runner.history, runner.obs = SimpleNamespace(value=torch.ones(1)), torch.ones(1)
                runner.load(checkpoint)
                torch.testing.assert_close(runner.algorithm.state_dict(), algorithm.state_dict())
                torch.testing.assert_close(torch.get_rng_state(), rng)
                self.assertEqual((runner.iteration, runner.sim_steps), (10, 1234))
                runner.command.return_sampler.load_state_dict.assert_called_once_with({"marker": 17})
                runner.motion_stats.load_state_dict.assert_called_once_with({"marker": 23})
                self.assertIsNone(runner.obs)
                self.assertIsNone(runner.history.value)


if __name__ == "__main__":
    unittest.main()
