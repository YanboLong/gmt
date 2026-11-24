r"""用途：
Trajectory category boundaries and incremental manifest publication.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_motion_classification.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("classify_a3u_motions", ROOT / "dlc_scripts/classify_a3u_motions.py")
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool
spec.loader.exec_module(tool)


class MotionClassificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.geometry = {name: [[0., 0., -.07]] for name in ("left_ankle_roll_Link", "right_ankle_roll_Link")}
        self.geometry_path = self.root / "geometry.json"
        self.geometry_path.write_text(json.dumps(self.geometry))

    def motion(self, name="clip.npz", posture="standing", n=100, xyzw=False):
        names = ["pelvis_link", "left_ankle_roll_Link", "right_ankle_roll_Link", "left_knee_Link", "right_knee_Link"]
        pos = np.zeros((n, 5, 3))
        pos[:, 0, 2], pos[:, 1:3, 2], pos[:, 3:, 2] = .9, .07, .5
        joints = np.zeros((n, 2))
        if posture == "kneel":
            pos[:, 0, 2], pos[:, 3:, 2], joints[:] = .65, .10, 1.2
        elif posture == "floor":
            pos[:, 0, 2], pos[:, 3:, 2], joints[:] = .20, .10, 1.2
        elif posture == "walk":
            t = np.arange(n) / 50
            pos[:, :, 0] = (t * .5)[:, None]
            joints[:] = (.4 + .2 * np.sin(t * 8))[:, None]
        quat = np.zeros((n, 5, 4))
        quat[..., 3 if xyzw else 0] = 1
        path = self.root / name
        np.savez(path, fps=50., body_names=names, joint_names=["left_knee_joint", "right_knee_joint"],
                 body_pos_w=pos, body_quat_w=quat, joint_pos=joints,
                 quaternion_order="xyzw" if xyzw else "wxyz")
        return {"path": name, "dataset": 0, "frames": n, "fps": 50., "size_bytes": path.stat().st_size}

    def test_postures_are_exclusive_and_prioritized(self):
        for posture in ("standing", "kneel", "floor"):
            motion = self.motion(f"{posture}.npz", posture=posture)
            row = tool.classify_motion(self.root / motion["path"], motion, self.geometry)
            self.assertEqual(row["frames_by_class"][posture], 100)
            self.assertEqual(sum(row["frames_by_class"].values()), 100)

    def test_walk_and_quaternion_orders_agree(self):
        first = self.motion("walk_wxyz.npz", posture="walk")
        second = self.motion("walk_xyzw.npz", posture="walk", xyzw=True)
        a = tool.classify_motion(self.root / first["path"], first, self.geometry)
        b = tool.classify_motion(self.root / second["path"], second, self.geometry)
        self.assertEqual(a, b)
        self.assertGreater(a["frames_by_class"]["walk"], 80)

    def test_single_frame_is_retained_and_stale_metadata_rejected(self):
        motion = self.motion(n=1)
        result = tool.classify_motion(self.root / motion["path"], motion, self.geometry)
        self.assertEqual(result["frames_by_class"]["unknown"], 1)
        with self.assertRaisesRegex(ValueError, "differs"):
            tool.classify_motion(self.root / motion["path"], dict(motion, frames=2), self.geometry)

    def test_cache_reuse_and_new_motion_classification(self):
        old = self.motion()
        index = self.root / "index.json"
        catalogue = {"schema": "gmt-motion-index-v1", "root": ".", "datasets": [{"name": "test", "weight": 1}],
                     "motions": [old]}
        index.write_text(json.dumps(catalogue))
        cache = self.root / "cache.jsonl"
        metadata = {"type": "metadata", "schema": tool.SCHEMA,
                    "rules_sha256": tool.digest(tool.RULES), "geometry_sha256": tool.digest(self.geometry)}
        counts = dict.fromkeys(tool.LABELS, 0)
        counts["standing"] = 100
        cache.write_text(json.dumps(metadata) + "\n" + json.dumps({**old, "frames_by_class": counts}) + "\n")
        # The cached NPZ is deliberately absent: reusable rows must not reread it.
        (self.root / old["path"]).unlink()
        new = self.motion("new.npz", posture="kneel")
        catalogue["motions"].append(new)
        index.write_text(json.dumps(catalogue))
        args = SimpleNamespace(index=str(index), data_root=None, geometry=str(self.geometry_path),
                               output=str(self.root / "result.jsonl"), workers=1, cache=[str(cache)],
                               cache_index=None, cache_geometry=None)
        summary = tool.build(args)
        self.assertEqual((summary["reused_files"], summary["computed_files"], summary["errors"]), (1, 1, 0))
        rows = [json.loads(line) for line in Path(args.output).read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]["frames_by_class"]["kneel"], 100)
        with self.assertRaises(FileExistsError):
            tool.build(args)

    def test_changed_geometry_cannot_reuse_cache(self):
        motion = self.motion()
        cache = self.root / "cache.jsonl"
        cache.write_text(json.dumps({"type": "metadata", "schema": tool.SCHEMA,
                                     "rules_sha256": tool.digest(tool.RULES), "geometry_sha256": "wrong"}) + "\n")
        with self.assertRaisesRegex(ValueError, "geometry"):
            tool.read_caches([cache], {motion["path"]: motion}, tool.digest(self.geometry))


if __name__ == "__main__":
    unittest.main()
