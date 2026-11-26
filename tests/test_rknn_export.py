r"""用途：
CPU-only converter and checkpoint publication tests; no simulator or Toolkit2 required.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_rknn_export.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Keep these tests usable without importing Isaac Lab's environment registry.
converter = load_module("gmt_rknn_converter", ROOT / "tools/convert_onnx_to_rknn.py")
publisher = load_module(
    "gmt_rknn_publisher", ROOT / "source/whole_body_tracking/whole_body_tracking/utils/rknn_export.py"
)
installer = load_module("gmt_rknn_installer", ROOT / "tools/setup_rknn.py")


def make_model(path, inputs=("observations",), output="actions", width=29, with_motion=False):
    def tensor(name):
        return onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, width])

    nodes = [onnx.helper.make_node("Identity", [inputs[0]], [output])]
    if len(inputs) == 2:
        nodes = [onnx.helper.make_node("Add", list(inputs), [output])]
    input_values, outputs = [tensor(name) for name in inputs], [tensor(output)]
    if with_motion:
        input_values.append(tensor("time_step"))
        outputs.append(tensor("joint_pos"))
        nodes.append(onnx.helper.make_node("Identity", ["time_step"], ["joint_pos"]))
    model = onnx.helper.make_model(
        onnx.helper.make_graph(nodes, "policy", input_values, outputs),
        opset_imports=[onnx.helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.helper.set_model_props(model, {"joint_names": "preserved"})
    onnx.save(model, path)


class ConverterTests(unittest.TestCase):
    def test_extracts_policy_without_motion_lookup_and_keeps_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            source, dest = Path(directory) / "source.onnx", Path(directory) / "deploy.onnx"
            make_model(source, inputs=("obs",), with_motion=True)
            before = source.read_bytes()
            original, prepared, output = converter.prepare(source, dest)
            self.assertEqual([v.name for v in prepared.get_inputs()], ["obs"])
            self.assertEqual([v.name for v in prepared.get_outputs()], ["actions"])
            for data in converter.samples_for(prepared, None)[0]:
                expected = original.run([output], {**data, "time_step": np.ones((1, 29), dtype=np.float32)})[0]
                np.testing.assert_array_equal(prepared.run([output], data)[0], expected)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(onnx.load(dest).metadata_props[0].value, "preserved")

    def test_interfaces_support_supermimic_segments_and_other_robot_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            source, dest = Path(directory) / "source.onnx", Path(directory) / "deploy.onnx"
            for inputs, output, width in (
                (("observations",), "actions", 1720),
                (("obs",), "actions", 63),
                (("cmd_flat",), "motion_token", 40),
                (("proprio_flat", "motion_token"), "actions", 31),
                (("obs_dict",), "encoded_tokens", 64),
                (("motion_token",), "cmd_recon", 640),
            ):
                with self.subTest(inputs=inputs, output=output):
                    make_model(source, inputs, output, width)
                    _, prepared, name = converter.prepare(source, dest)
                    self.assertEqual([v.name for v in prepared.get_inputs()], list(inputs))
                    self.assertEqual(name, output)

    def test_rejects_policy_dependent_on_motion_time(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "bad.onnx"
            make_model(source, inputs=("time_step",))
            with self.assertRaisesRegex(ValueError, "input interface"):
                converter.prepare(source, Path(directory) / "unused.onnx")

    def test_rknn_numerical_failure_preserves_last_file_and_releases_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source, destination = directory / "source.onnx", directory / "policy.rknn"
            make_model(source)
            destination.write_bytes(b"last validated model")
            runtime = Mock()
            for name in ("config", "load_onnx", "build", "export_rknn", "init_runtime"):
                getattr(runtime, name).return_value = 0
            runtime.inference.return_value = [np.full((1, 29), 100, dtype=np.float32)]
            args = SimpleNamespace(
                output=destination,
                prepare_only=False,
                overwrite=True,
                inputs_dir=None,
                verbose=False,
                atol=0.02,
                rtol=0.02,
                token_atol=0.0625,
            )
            with self.assertRaisesRegex(ValueError, "comparison failed"):
                converter.convert(source, directory, args, Mock(return_value=runtime))
            self.assertEqual(destination.read_bytes(), b"last validated model")
            runtime.release.assert_called_once()
            runtime.config.assert_called_once_with(
                target_platform="rk3588", disable_rules=["remove_reshape_after_div"]
            )
            self.assertEqual(sorted(p.name for p in directory.iterdir()), ["policy.rknn", "source.onnx"])


class InstallationTests(unittest.TestCase):
    def test_dsw_installs_only_into_existing_shared_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".dsw-runtime.json").write_text('{"ready": true}')
            environment = root / "conda/envs/rknn"
            (environment / "conda-meta").mkdir(parents=True)
            (environment / "bin").mkdir()
            (environment / "bin/python").touch()
            with (
                patch.multiple(installer, ROOT=root, DSW_ENVIRONMENT=environment),
                patch.object(installer.venv, "EnvBuilder") as venv,
                patch.object(installer.subprocess, "run") as run,
            ):
                installer.main()
            venv.assert_not_called()
            self.assertTrue(run.called)
            for call in run.call_args_list:
                self.assertEqual(call.args[0][0], str(environment / "bin/python"))

    def test_missing_conda_environment_never_creates_a_repository_venv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".dsw-runtime.json").write_text('{"ready": true}')
            with (
                patch.multiple(installer, ROOT=root, DSW_ENVIRONMENT=root / "absent"),
                patch.object(installer.venv, "EnvBuilder") as venv,
                patch.object(installer.subprocess, "run") as run,
            ):
                with self.assertRaisesRegex(SystemExit, "conda create"):
                    installer.main()
            venv.assert_not_called()
            run.assert_not_called()


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.python = self.root / ".venv-rknn/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        self.directory = self.root / "run/exported"
        self.directory.mkdir(parents=True)
        self.repository_patch = patch.object(publisher, "REPOSITORY", self.root)
        self.repository_patch.start()
        self.addCleanup(self.repository_patch.stop)

    def fake_convert(self, command, **kwargs):
        self.assertEqual(command[0], str(self.python))
        self.assertEqual(command[1], "-I")
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertNotIn("PYTHONPATH", kwargs["env"])
        self.assertNotIn("PYTHONHOME", kwargs["env"])
        source, output = Path(command[3]), Path(command[-1])
        output.write_bytes(source.read_bytes())
        output.with_suffix(".rknn.json").write_text(json.dumps({"source": str(source)}))

    def test_successive_checkpoints_replace_single_latest_model(self):
        with patch.object(publisher.subprocess, "run", side_effect=self.fake_convert) as run:
            for iteration in (100, 200):
                checkpoint = self.root / "run" / f"model_{iteration}.pt"
                source = self.directory / f"model_{iteration}.onnx"
                source.write_text(str(iteration))
                report = publisher.export_checkpoint_rknn({"policy.rknn": source}, checkpoint)
                self.assertEqual(report["checkpoint"], str(checkpoint))
                self.assertEqual((self.directory / "policy.rknn").read_text(), str(iteration))
            self.assertEqual(run.call_count, 2)
        self.assertEqual([p.name for p in self.directory.glob("*.rknn")], ["policy.rknn"])
        manifest = json.loads((self.directory / "rknn_manifest.json").read_text())
        self.assertTrue(manifest["checkpoint"].endswith("model_200.pt"))
        self.assertFalse(list(self.directory.glob(".rknn-*")))

    def test_failed_decoder_keeps_entire_previous_set_and_manifest(self):
        models = {}
        for name in ("gmt_encoder", "gmt_decoder", "policy"):
            (self.directory / f"{name}.rknn").write_bytes(b"old")
            source = self.directory / f"{name}.onnx"
            source.write_bytes(b"new")
            models[f"{name}.rknn"] = source
        manifest = self.directory / "rknn_manifest.json"
        manifest.write_text("old manifest")

        def fail_second(command, **kwargs):
            if "decoder" in command[3]:
                raise subprocess.CalledProcessError(1, command)
            self.fake_convert(command, **kwargs)

        with patch.object(publisher.subprocess, "run", side_effect=fail_second):
            result = publisher.export_checkpoint_rknn(models, self.root / "run/model_200.pt")
        self.assertIsNone(result)
        for name in models:
            self.assertEqual((self.directory / name).read_bytes(), b"old")
        self.assertEqual(manifest.read_text(), "old manifest")
        self.assertFalse(list(self.directory.glob(".rknn-*")))
        self.assertIn("ERROR", (self.directory / "rknn_export.log").read_text())

    def test_bundled_checkpoint_publishes_latest_export_at_run_level(self):
        checkpoint = self.root / 'run/model_200/model_200.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        source = self.directory / 'policy.onnx'
        source.write_text('new')
        with patch.object(publisher.subprocess, 'run', side_effect=self.fake_convert):
            report = publisher.export_checkpoint_rknn({'policy.rknn': source}, checkpoint)
        self.assertEqual(report['checkpoint'], str(checkpoint))
        self.assertTrue((self.directory / 'rknn_manifest.json').is_file())
        self.assertFalse((checkpoint.parent / 'exported').exists())

    def test_missing_dependencies_are_explicit_and_do_not_abort_checkpoint_save(self):
        self.python.unlink()
        result = publisher.export_checkpoint_rknn(
            {"policy.rknn": self.directory / "policy.onnx"}, self.root / "model.pt"
        )
        self.assertIsNone(result)
        self.assertIn("tools/setup_rknn.py", (self.root / "exported/rknn_export.log").read_text())

    def test_local_checkout_keeps_using_venv_even_when_shared_environment_exists(self):
        shared_python = self.root / "conda/envs/rknn/bin/python"
        shared_python.parent.mkdir(parents=True)
        shared_python.touch()
        with patch.object(publisher, "DSW_RKNN_PYTHON", shared_python):
            self.assertEqual(publisher.rknn_python(), self.python)

    def test_explicit_shared_converter_works_without_dsw_marker(self):
        self.python = self.root / "shared/rknn/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        source = self.directory / "policy.onnx"
        source.write_text("current DLC policy")
        with (
            patch.dict(publisher.os.environ, {"GMT_RKNN_PYTHON": str(self.python)}),
            patch.object(publisher.subprocess, "run", side_effect=self.fake_convert),
        ):
            result = publisher.export_checkpoint_rknn({"policy.rknn": source}, self.root / "run/model_100.pt")
            self.assertEqual(result["python"], str(self.python))
            (self.root / ".dsw-runtime.json").write_text('{"ready": true}')
            self.assertEqual(publisher.rknn_python(), self.python)

    def test_invalid_explicit_converter_never_falls_back(self):
        missing = self.root / "missing/bin/python"
        with (
            patch.dict(publisher.os.environ, {"GMT_RKNN_PYTHON": str(missing)}),
            patch.object(publisher.subprocess, "run") as run,
        ):
            self.assertIsNone(publisher.export_checkpoint_rknn({}, self.root / "run/model_100.pt"))
        run.assert_not_called()
        self.assertIn(str(missing), (self.directory / "rknn_export.log").read_text())
        with patch.dict(publisher.os.environ, {"GMT_RKNN_PYTHON": "relative/python"}):
            with self.assertRaisesRegex(ValueError, "absolute"):
                publisher.rknn_python()

    def test_dsw_save_uses_shared_conda_and_records_interpreter(self):
        (self.root / ".dsw-runtime.json").write_text('{"ready": true}')
        self.python = self.root / "conda/envs/rknn/bin/python"
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        source = self.directory / "policy.onnx"
        source.write_text("current policy")
        with (
            patch.object(publisher, "DSW_RKNN_PYTHON", self.python),
            patch.object(publisher.subprocess, "run", side_effect=self.fake_convert),
        ):
            report = publisher.export_checkpoint_rknn({"policy.rknn": source}, self.root / "run/model_100.pt")
        self.assertEqual(report["python"], str(self.python))
        self.assertIn(str(self.python), (self.directory / "rknn_export.log").read_text())

    def test_missing_dsw_environment_does_not_fall_back_to_repository_venv(self):
        (self.root / ".dsw-runtime.json").write_text('{"ready": true}')
        missing = self.root / "missing-conda/bin/python"
        with (
            patch.object(publisher, "DSW_RKNN_PYTHON", missing),
            patch.object(publisher.subprocess, "run") as run,
        ):
            result = publisher.export_checkpoint_rknn({}, self.root / "run/model_100.pt")
        self.assertIsNone(result)
        run.assert_not_called()
        self.assertIn(str(missing), (self.directory / "rknn_export.log").read_text())


if __name__ == "__main__":
    unittest.main()
