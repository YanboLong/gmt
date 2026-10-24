"""Verify PPO checkpoint hooks export only the current ONNX set, after metadata is attached."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner, MyOnPolicyRunner, OnPolicyRunner


class CheckpointHooksTests(unittest.TestCase):
    def run_save(self, runner_type, directory, fail_onnx=False):
        checkpoint = directory / "model_50.pt"
        runner = object.__new__(runner_type)
        runner.env = SimpleNamespace(unwrapped=object())
        runner.alg = SimpleNamespace(policy=object())
        runner.obs_normalizer = None
        exported = directory / "exported"
        exported.mkdir(exist_ok=True)
        # A prior optional decoder must not be converted as part of this save.
        (exported / "gmt_motion_ref_decoder.onnx").write_text("stale")

        def save_onnx(*args, **kwargs):
            self.assertTrue(checkpoint.exists())
            if fail_onnx:
                raise RuntimeError("intentional ONNX failure")
            paths = [exported / name for name in ("policy.onnx", "gmt_encoder.onnx", "gmt_decoder.onnx")]
            for path in paths:
                path.write_text("new ONNX")
            return [str(path) for path in paths]

        def metadata(*args):
            (exported / "policy.onnx").write_text("new ONNX with metadata")

        def check_rknn(models, path):
            self.assertEqual(path, str(checkpoint))
            self.assertEqual(set(models), {"policy.rknn", "gmt_encoder.rknn", "gmt_decoder.rknn"})
            self.assertEqual(models["policy.rknn"].read_text(), "new ONNX with metadata")

        module = SimpleNamespace(export_motion_policy_as_onnx=save_onnx, attach_onnx_metadata=metadata)
        with (
            patch.object(OnPolicyRunner, "save", side_effect=lambda *args: checkpoint.touch()),
            patch.dict(sys.modules, {"whole_body_tracking.utils.exporter": module}),
            patch(
                "whole_body_tracking.utils.my_on_policy_runner.export_checkpoint_rknn", side_effect=check_rknn
            ) as rknn,
        ):
            runner.save(str(checkpoint))
        self.assertTrue(checkpoint.exists())
        if fail_onnx:
            rknn.assert_not_called()
        else:
            rknn.assert_called_once()

    def test_both_ppo_runners_export_after_metadata(self):
        for runner_type in (MotionOnPolicyRunner, MyOnPolicyRunner):
            with self.subTest(runner=runner_type), tempfile.TemporaryDirectory() as directory:
                self.run_save(runner_type, Path(directory))

    def test_onnx_failure_never_converts_stale_files(self):
        with tempfile.TemporaryDirectory() as directory:
            self.run_save(MotionOnPolicyRunner, Path(directory), fail_onnx=True)


if __name__ == "__main__":
    unittest.main()
