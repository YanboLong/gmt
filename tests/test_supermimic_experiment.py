r"""用途：
Resource guards must distinguish a shared display process from new training work.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_experiment.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import os
import sys
import unittest
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/supermimic"))
from experiment import Experiment, blocking_gpu_pids, process_identity


class ResourceGuardTest(unittest.TestCase):
    def test_fingerprint_includes_refactored_implementations_and_shared_names(self):
        experiment = Experiment.__new__(Experiment)
        experiment.library = []
        source = experiment.inputs_fingerprint()["source"]
        prefix = "source/whole_body_tracking/whole_body_tracking/"
        for path in (
            "supermimic/learning/algorithm.py",
            "supermimic/mdp/rewards.py",
            "supermimic/task_config/mdp.py",
            "supermimic/scene_terrain.py",
            "robots/a3u_names.py",
        ):
            self.assertIn(prefix + path, source)

    def test_verified_existing_process_can_share_gpu(self):
        pid = os.getpid()
        self.assertEqual(blocking_gpu_pids([pid], {pid: process_identity(pid)}), [])

    def test_reused_pid_cannot_inherit_permission(self):
        pid = os.getpid()
        identity = process_identity(pid)
        stale = (str(int(identity[0]) - 1), identity[1])
        self.assertEqual(blocking_gpu_pids([pid], {pid: stale}), [pid])

    def test_vanished_and_unknown_processes_are_not_allowed(self):
        self.assertEqual(blocking_gpu_pids([91, 92], {91: None}, identify=lambda _: None), [91, 92])

    def guarded_wait(self, occupied, free):
        experiment = Experiment.__new__(Experiment)
        experiment.args = SimpleNamespace(gpu_min_free_mib=18432)
        experiment.shared_gpu = {}
        updates = []
        experiment.update = lambda **fields: updates.append(fields)
        with (
            patch("experiment.subprocess.check_output", side_effect=[occupied, str(free)]),
            patch("experiment.time.sleep", side_effect=InterruptedError("wait requested")),
            suppress(InterruptedError),
        ):
            experiment.wait_gpu()
        return updates

    def test_free_memory_is_required_even_without_other_compute(self):
        state = self.guarded_wait("", 18000)[0]
        self.assertEqual(state["status"], "waiting_gpu")
        self.assertEqual(state["blocking_gpu_pids"], [])
        self.assertEqual(state["free_gpu_mib"], 18000)

    def test_unknown_compute_blocks_even_with_free_memory(self):
        state = self.guarded_wait("999", 24000)[0]
        self.assertEqual(state["blocking_gpu_pids"], [999])

    def test_empty_gpu_with_enough_memory_proceeds(self):
        self.assertEqual(self.guarded_wait("", 24000), [])


if __name__ == "__main__":
    unittest.main()
