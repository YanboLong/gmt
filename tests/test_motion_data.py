import unittest
import numpy as np
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("motion_data", Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/utils/motion_data.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
load_motion_arrays = module.load_motion_arrays

class MotionDataTest(unittest.TestCase):
    def setUp(self):
        self.d = dict(joint_pos=np.array([[1, 2], [3, 4]]), joint_vel=np.zeros((2, 2)),
                      body_pos_w=np.arange(18).reshape(2, 3, 3), body_quat_w=np.ones((2, 3, 4)),
                      body_lin_vel_w=np.zeros((2, 3, 3)), body_ang_vel_w=np.zeros((2, 3, 3)))

    def test_named_axes_are_independent(self):
        self.d.update(joint_names=np.array(['b', 'a']), body_names=np.array(['z', 'x', 'y']), quaternion_order=np.array('wxyz'))
        a, order = load_motion_arrays(self.d, [20, 30], ['a', 'b'], ['x', 'y'])
        np.testing.assert_array_equal(a['joint_pos'], [[2, 1], [4, 3]])
        np.testing.assert_array_equal(a['body_pos_w'], self.d['body_pos_w'][:, [1, 2]])
        self.assertEqual(order, 'wxyz')

    def test_wxyz_conversion(self):
        spec = importlib.util.spec_from_file_location("helpers", Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/utils/helpers.py")
        helpers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        q, order = helpers.as_xyzw_quats(np.array([[[1., 0., 0., 0.]]]), "wxyz")
        np.testing.assert_array_equal(q, [[[0., 0., 0., 1.]]])
        self.assertEqual(order, "wxyz")

    def test_large_yaw_wxyz_is_not_classified_as_xyzw(self):
        spec = importlib.util.spec_from_file_location("helpers", Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/utils/helpers.py")
        helpers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        yaw = np.deg2rad(np.linspace(100.0, 260.0, 40))
        half = yaw / 2.0
        # |z| > |w|, so the old |w| vs |z| check would call this xyzw and leave it unconverted.
        q_wxyz = np.stack([np.cos(half), np.zeros(40), np.zeros(40), np.sin(half)], axis=-1)
        self.assertGreater(np.abs(q_wxyz[:, 3]).mean(), np.abs(q_wxyz[:, 0]).mean())
        converted, order = helpers.as_xyzw_quats(q_wxyz)
        self.assertEqual(order, "wxyz")
        np.testing.assert_allclose(converted, np.stack([np.zeros(40), np.zeros(40), np.sin(half), np.cos(half)], axis=-1))
        q_xyzw = np.stack([np.zeros(40), np.zeros(40), np.sin(half), np.cos(half)], axis=-1)
        _, xyzw_order = helpers.as_xyzw_quats(q_xyzw)
        self.assertEqual(xyzw_order, "xyzw")

    def test_legacy_indexes(self):
        a, order = load_motion_arrays(self.d, [2, 0])
        np.testing.assert_array_equal(a['body_pos_w'], self.d['body_pos_w'][:, [2, 0]])
        self.assertIsNone(order)

    def test_invalid_metadata(self):
        for extra in [dict(joint_names=np.array(['a', 'a'])), dict(joint_names=np.array(['a', 'b'])),
                      dict(quat_order=np.array('xyzw'), quaternion_order=np.array('wxyz'))]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                load_motion_arrays(self.d | extra, [0], ['a', 'missing'], ['z'])

    def test_missing_body_name(self):
        self.d['body_names'] = np.array(['a', 'b', 'c'])
        with self.assertRaisesRegex(ValueError, 'Missing body_names'):
            load_motion_arrays(self.d, [0], body_names=['missing'])

    def test_invalid_arrays(self):
        for extra in [dict(joint_vel=np.zeros((1, 2))), dict(joint_pos=np.full((2, 2), np.nan))]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                load_motion_arrays(self.d | extra, [0])

if __name__ == '__main__':
    unittest.main()
