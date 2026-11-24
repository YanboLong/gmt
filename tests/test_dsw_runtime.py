r"""用途：
Deployment storage and locking contracts, without launching a simulator.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_dsw_runtime.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import fcntl
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bootstrap = load_module("gmt_test_bootstrap", ROOT / "scripts/_bootstrap.py")
remote = load_module("gmt_test_remote", ROOT / "tools/_dsw_remote.py")


class DswRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.code = self.base / "private/gmt"
        self.code.mkdir(parents=True)
        self.shared = self.base / "shared/gmt"
        for name in ("logs", "data"):
            (self.shared / name).mkdir(parents=True)
        self.lock = self.code.parent / ".gmt-sync.lock"
        self.marker = self.code / ".dsw-runtime.json"
        self.config = {
            "ready": True, "lock_path": str(self.lock), "shared_mount": str(self.shared.parent),
            "logs_dir": str(self.shared / "logs"), "data_dir": str(self.shared / "data"),
            "private_code": True,
        }

    def deploy(self):
        for name in ("logs", "data"):
            (self.code / name).symlink_to(self.shared / name)
        self.marker.write_text(json.dumps(self.config))

    def test_local_logs_follow_checkout_not_shell_working_directory(self):
        with patch.object(bootstrap, "_REPO_ROOT", self.code):
            self.assertEqual(bootstrap.training_log_root("test"), self.code / "logs/rsl_rl/test")
            self.assertIsNone(bootstrap.acquire_training_lease())

    def test_explicit_dlc_log_root(self):
        with patch.object(bootstrap, "_REPO_ROOT", self.code):
            with patch.dict(bootstrap.os.environ, {"GMT_TRAINING_LOG_ROOT": str(self.shared)}):
                self.assertEqual(bootstrap.training_log_root("sonic_v1"), self.shared / "sonic_v1")
            with patch.dict(bootstrap.os.environ, {"GMT_TRAINING_LOG_ROOT": "relative/logs"}):
                with self.assertRaises(ValueError):
                    bootstrap.training_log_root("sonic_v1")

    def test_server_logs_resolve_to_cpfs_and_refuse_missing_mount(self):
        self.deploy()
        with patch.object(bootstrap, "_REPO_ROOT", self.code):
            with patch.object(bootstrap.os.path, "ismount", return_value=True):
                self.assertEqual(bootstrap.training_log_root("test"), self.shared / "logs/rsl_rl/test")
            with patch.object(bootstrap.os.path, "ismount", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "CPFS"):
                    bootstrap.training_log_root("test")

    def test_training_blocks_sync_and_sync_blocks_training(self):
        self.deploy()
        with patch.object(bootstrap, "_REPO_ROOT", self.code), patch.object(bootstrap.os.path, "ismount", return_value=True):
            lease = bootstrap.acquire_training_lease()
            try:
                with self.lock.open("a") as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                lease.close()
            with self.lock.open("a") as other:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "sync is in progress"):
                    bootstrap.acquire_training_lease()

    def test_interrupted_copy_cannot_start_training(self):
        self.deploy()
        self.config["ready"] = False
        self.marker.write_text(json.dumps(self.config))
        with patch.object(bootstrap, "_REPO_ROOT", self.code):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                bootstrap.acquire_training_lease()

    def test_remote_deployment_preserves_data_and_logs_and_requires_verification(self):
        sentinel = self.shared / "logs/model_7000.pt"
        sentinel.write_bytes(b"checkpoint")
        with (
            patch.multiple(remote, PRIVATE=self.code.parent, TARGET=self.code, SHARED=self.shared,
                           MARKER=self.marker, LOCK=self.lock),
            patch.object(remote, "check_storage"), patch.object(remote, "check_idle"),
            patch.object(remote, "git_state", return_value=None),
            patch.object(remote, "check_git_history"),
            patch.object(remote.sys, "argv", ["remote", "--apply"]),
            patch.object(remote.sys, "stdout", io.StringIO()),
        ):
            with patch.object(remote.sys, "stdin", io.StringIO("")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    remote.main()
            self.assertFalse(json.loads(self.marker.read_text())["ready"])
            with patch.object(remote.sys, "stdin", io.StringIO('{"verified": true}\n')):
                remote.main()
            self.assertTrue(json.loads(self.marker.read_text())["ready"])
            self.assertEqual(sentinel.read_bytes(), b"checkpoint")
            self.assertEqual((self.code / "logs").resolve(), self.shared / "logs")

    def test_unexpected_logs_directory_is_never_replaced(self):
        (self.code / "logs").mkdir()
        sentinel = self.code / "logs/keep.pt"
        sentinel.write_bytes(b"keep")
        with (
            patch.multiple(remote, PRIVATE=self.code.parent, TARGET=self.code, SHARED=self.shared,
                           MARKER=self.marker, LOCK=self.lock),
            patch.object(remote, "check_storage"), patch.object(remote, "check_idle"),
            patch.object(remote.sys, "argv", ["remote", "--apply"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "unexpected"):
                remote.main()
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_verify_rejects_incomplete_runtime(self):
        self.deploy()
        self.config["ready"] = False
        self.marker.write_text(json.dumps(self.config))
        with (
            patch.multiple(remote, TARGET=self.code, SHARED=self.shared, MARKER=self.marker),
            patch.object(remote, "check_storage"),
            patch.object(remote.sys, "argv", ["remote", "--verify"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                remote.main()

    def test_shared_destination_has_its_own_lock_and_keeps_default_compatible(self):
        with patch.multiple(remote, PRIVATE=remote.PRIVATE, TARGET=remote.TARGET,
                            MARKER=remote.MARKER, LOCK=remote.LOCK):
            root = Path('/mnt/workspace/yanbo/src/gmt/test_32_gpu')
            remote.configure_destination(str(root / 'test02'))
            first_lock = remote.LOCK
            self.assertEqual(remote.TARGET, root / 'test02')
            self.assertEqual(remote.MARKER, root / 'test02/.dsw-runtime.json')
            remote.configure_destination(str(root / 'test03'))
            self.assertNotEqual(remote.LOCK, first_lock)
            remote.configure_destination('/opt/yanbo/gmt/')
            self.assertEqual(remote.LOCK, Path('/opt/yanbo/.gmt-sync.lock'))

    def test_destination_cannot_target_shared_data_logs_or_parent_directory(self):
        for path in ('/', '/mnt/workspace/yanbo/src/gmt', '/mnt/workspace/yanbo/src/gmt/data',
                     '/mnt/workspace/yanbo/src/gmt/logs', '/mnt/workspace/yanbo/src/gmt/test_32_gpu',
                     '/opt/yanbo', '/opt/yanbo/../other', 'relative/code'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                remote.validate_destination(path)


if __name__ == "__main__":
    unittest.main()
