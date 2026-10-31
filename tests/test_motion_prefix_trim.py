"""A removed startup discontinuity must not remain in derived velocities."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.trim_motion_prefix import trim_motion_prefix


class MotionPrefixTrimTest(unittest.TestCase):
    def test_alignment_velocity_and_original_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source.npz", Path(directory) / "trimmed.npz"
            t = np.arange(8) / 50
            root = np.column_stack((2 * t, t * 0, t * 0 + 1))
            root[0, 0] = 50
            rotations = Rotation.from_euler("z", (3 * t)[:, None]).as_quat()[:, [3, 0, 1, 2]]
            np.savez(source, fps=50., joint_pos=(4*t)[:, None], joint_vel=np.ones((8, 1))*999,
                     body_pos_w=root[:, None], body_quat_w=rotations[:, None],
                     body_lin_vel_w=np.ones((8, 1, 3))*999, body_ang_vel_w=np.ones((8, 1, 3))*999,
                     root_pos=root, root_rot=rotations, quaternion_order="wxyz", joint_names=["hip"],
                     temporal_processing=json.dumps({"trimmed_frames": 0}))
            original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            record = trim_motion_prefix(source, output, 3)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_hash)
            self.assertEqual(record["removed_seconds"], .06)
            with np.load(output) as result:
                np.testing.assert_equal(result["root_pos"], root[3:])
                np.testing.assert_equal(result["root_rot"], rotations[3:])
                np.testing.assert_allclose(result["joint_vel"], 4)
                np.testing.assert_allclose(result["body_lin_vel_w"], np.broadcast_to([2, 0, 0], (5, 1, 3)))
                np.testing.assert_allclose(result["body_ang_vel_w"], np.broadcast_to([0, 0, 3], (5, 1, 3)), atol=1e-6)
                self.assertEqual(result["joint_names"].tolist(), ["hip"])
                self.assertEqual(json.loads(str(result["temporal_processing"]))["trimmed_frames"], 3)
            with self.assertRaises(ValueError):
                trim_motion_prefix(source, source, 3)
            with self.assertRaises(ValueError):
                trim_motion_prefix(source, output, 3)


if __name__ == "__main__":
    unittest.main()
