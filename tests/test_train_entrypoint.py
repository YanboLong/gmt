"""Training dispatch tests: never import a simulator or launch a trainer."""

import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gmt_train", ROOT / "scripts/train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


class TrainEntrypointTest(unittest.TestCase):
    def test_dispatch_preserves_trainer_and_hydra_arguments(self):
        cases = (
            (["--task", "Tracking-Flat-A3U-SuperMimic-v0"], "rsl_rl/train.py"),
            (["--task", "Tracking-Terrain-A3U-SuperMimic-v0", "--check"], "rsl_rl/train.py"),
            (["--task=Tracking-Flat-A3U-Sonic-v0"], "rsl_rl/train.py"),
            (["--task=Tracking-Flat-A3U-Sonic-v1", "--distributed"], "rsl_rl/train.py"),
            (["--task", "Tracking-Flat-G1-v0"], "rsl_rl/train.py"),
        )
        for task_args, backend in cases:
            with self.subTest(backend=backend, task=task_args), patch.object(train.os, "execv") as execute:
                argv = [*task_args, "--motion_file", "data/path with spaces", "--viz", "none", "agent.seed=7"]
                train.main(argv)
                execute.assert_called_once_with(
                    sys.executable, [sys.executable, str(ROOT / "scripts" / backend), *argv]
                )

    def test_help_without_task_does_not_launch_a_trainer(self):
        with patch.object(train.os, "execv") as execute, contextlib.redirect_stdout(io.StringIO()) as output:
            train.main(["--help"])
        execute.assert_not_called()
        self.assertIn("--task", output.getvalue())

    def test_trainer_help_is_forwarded(self):
        argv = ["--task", "Tracking-Flat-A3U-SuperMimic-v0", "--help"]
        with patch.object(train.os, "execv") as execute:
            train.main(argv)
        self.assertEqual(execute.call_args.args[1][2:], argv)

    def test_missing_task_and_unsupported_check_never_start_training(self):
        for argv in ([], ["--check"], ["--task", "Tracking-Flat-A3U-Sonic-v0", "--check"]):
            with (
                self.subTest(argv=argv),
                patch.object(train.os, "execv") as execute,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                train.main(argv)
            self.assertEqual(error.exception.code, 2)
            execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
