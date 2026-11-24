r"""用途：
验证动作源路径解析、YAML 数据集选择、目录权重及历史配置兼容性。

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_motion_data.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import unittest
import numpy as np
import importlib.util
import ast
import tempfile
from types import SimpleNamespace
from pathlib import Path
spec = importlib.util.spec_from_file_location("motion_data", Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking/utils/motion_data.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
load_motion_arrays = module.load_motion_arrays


class MotionDatasetConfigTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / 'config/a3u/motion_sets/v1_v2/config.yaml'
        self.config.parent.mkdir(parents=True)
        for dataset, files in [('v1', ['a.npz', 'nested/b.npy']), ('v2', ['c.npz']), ('v3', ['large.npz'])]:
            for name in files:
                path = self.root / 'data' / dataset / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

    def parse(self, text):
        self.config.write_text(text)
        return module.load_motion_dataset_config(self.config, repository_root=self.root)

    def production_weights(self, infos):
        # Execute the actual production weight branch without importing IsaacLab.
        import torch
        path = Path(__file__).resolve().parents[1] / 'source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py'
        nodes = ast.parse(path.read_text())
        branch = next(node for node in ast.walk(nodes) if isinstance(node, ast.If)
                      and ast.unparse(node.test) == 'folder_infos and folder_infos[0][1] is not None')
        state = SimpleNamespace(motion_lengths=torch.tensor([10, 30, 160]), device='cpu')
        exec(compile(ast.Module(body=[branch], type_ignores=[]), str(path), 'exec'),
             {'self': state, 'folder_infos': infos, 'torch': torch})
        return state.motion_sample_weights.numpy()

    def test_default_selection_preserves_global_frame_weighting(self):
        infos = self.parse('root: data\ndatasets:\n  - path: v1\n  - path: v2\n')
        self.assertEqual([(n, w, len(f)) for n, w, f in infos], [('v1', None, 2), ('v2', None, 1)])
        self.assertTrue(all('/v3/' not in f for _, _, files in infos for f in files))
        np.testing.assert_allclose(self.production_weights(infos), [.05, .15, .8])
        np.testing.assert_array_equal(self.production_weights(infos), self.production_weights(None))

    def test_explicit_weights_set_folder_priors(self):
        infos = self.parse('root: data\ndatasets:\n  - path: v1\n    weight: 2\n  - path: v2\n    weight: 1\n')
        np.testing.assert_allclose(self.production_weights(infos), [1/6, 1/2, 1/3])

    def test_legacy_paths_and_default_weights_are_preserved(self):
        import os
        relative = os.path.relpath(self.root / 'data/v1', self.config.parent)
        for entries in [f'  {relative}: 1.0\n', f'  - path: {relative}\n']:
            infos = self.parse('subfolders:\n' + entries)
            self.assertEqual(infos[0][1], 1.)
            self.assertEqual(len(infos[0][2]), 2)

    def test_absolute_root(self):
        infos = self.parse(f'root: {self.root / "data"}\ndatasets:\n  - path: v2\n')
        self.assertEqual(infos[0][2], [str(self.root / 'data/v2/c.npz')])

    def test_yaml_file_and_config_directory_resolve_identically(self):
        self.parse('root: data\ndatasets: [{path: v1}, {path: v2}]')
        expected = module.resolve_motion_source(self.config.parent, repository_root=self.root)
        self.assertEqual(module.resolve_motion_source(self.config, repository_root=self.root), expected)
        for filename in ('selected.yaml', 'selected.yml'):
            renamed = self.config.with_name(filename)
            renamed.write_text(self.config.read_text())
            self.assertEqual(module.resolve_motion_source(renamed, repository_root=self.root), expected)
        self.assertEqual(len(expected[0]), 3)

    def test_motion_file_and_plain_directory_remain_supported(self):
        folder = self.root / 'data/v1'
        files, infos = module.resolve_motion_source(folder)
        self.assertIsNone(infos)
        self.assertEqual(files, [str(folder / 'a.npz'), str(folder / 'nested/b.npy')])
        for file in files:
            self.assertEqual(module.resolve_motion_source(file), ([file], None))
        with self.assertRaises(FileNotFoundError):
            module.resolve_motion_source(self.root / 'missing.yaml')
        unsupported = self.root / 'unsupported.txt'
        unsupported.touch()
        with self.assertRaises(ValueError):
            module.resolve_motion_source(unsupported)

    def test_invalid_or_ambiguous_configs_fail(self):
        cases = [
            'datasets: []', 'dataset: []',
            'datasets: [{path: v1, weight: 1}, {path: v2}]',
            'datasets: [{path: v1}, {path: v1/nested}]',
            'datasets: [{path: missing}]',
            'datasets: [{path: v1, weight: 0}]',
            'datasets: [{path: v1, weight: -1}]',
            'datasets: [{path: v1, weight: .nan}]',
            'datasets: [{path: v1, weight: true}]',
            'datasets: [{path: v1, weight: null}]',
            'datasets: [{path: v1, weight: 1}]\nsubfolders: {}',
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises((ValueError, FileNotFoundError)):
                self.parse(text)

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
