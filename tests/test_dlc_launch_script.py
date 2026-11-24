r"""用途：
Exercise DLC argument construction without mounting CPFS or starting workers.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_dlc_launch_script.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DlcLaunchScriptTests(unittest.TestCase):
    def launch(self, overrides=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'scripts').mkdir()
            (root / 'scripts/train_dlc.py').touch()
            index, sampling, arguments = [root / name for name in ('motions.json', 'sampling.yaml', 'args')]
            index.write_text('{}')
            sampling.write_text('version: 1')
            python = root / 'python'
            python.write_text('#!/usr/bin/env bash\n'
                              'if [[ "$1" == - ]]; then cat >/dev/null; exit 0; fi\n'
                              'if [[ "$1" == */resilient_tee.py ]]; then cat; exit 0; fi\n'
                              'if [[ "$1" == scripts/train_dlc.py ]]; then printf "%s\\n" "$@" > "$GMT_TEST_ARGS"; fi\n')
            python.chmod(0o700)
            env = {key: value for key, value in os.environ.items() if not key.startswith('GMT_')}
            env.update(GMT_CODE=str(root), GMT_CPFS=str(root), GMT_PYTHON=str(python),
                       GMT_RKNN_PYTHON=str(python), GMT_LOGS=str(root / 'logs'),
                       GMT_MOTION_INDEX=str(index), GMT_SAMPLING_CONFIG=str(sampling),
                       GMT_TEST_ARGS=str(arguments), WORLD_SIZE='4', RANK='0', NPROC_PER_NODE='8',
                       MASTER_ADDR='master', MASTER_PORT='29500')
            env.update(overrides or {})
            subprocess.run(['bash', str(ROOT / 'dlc_scripts/launch_a3u_sonic_v1.sh')],
                           env=env, check=True, capture_output=True, text=True)
            return arguments.read_text().splitlines()

    def test_default_native_pool_is_fresh_and_uses_four_node_coordinates(self):
        args = self.launch()
        self.assertEqual(args[args.index('--nnodes') + 1], '4')
        self.assertEqual(args[args.index('--nproc-per-node') + 1], '8')
        self.assertEqual(args[args.index('--num_envs') + 1], '12288')
        self.assertEqual(args[args.index('--resume') + 1], 'false')
        self.assertIn('env.commands.motion.pool_sampling_strategy=s0_native', args)
        self.assertIn('env.commands.motion.pool_interval_iterations=250', args)
        self.assertIn('env.commands.motion.native_sync_interval_iterations=200', args)
        self.assertTrue(any(a.startswith('env.commands.motion.sampling_config=') for a in args))
        self.assertFalse(any('pool_replacement_fraction' in a or 'pool_resume_replan' in a for a in args))

    def test_auto_resume_requires_stable_run_and_keeps_bootstrap(self):
        args = self.launch({'GMT_AUTO_RESUME': '1', 'GMT_AUTO_RESUME_RUN': 'recovery-test',
                            'GMT_RESUME_RUN': 'original', 'GMT_CHECKPOINT': 'model_26500.pt'})
        self.assertEqual(args[args.index('--checkpoint') + 1], 'model_26500.pt')
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch({'GMT_AUTO_RESUME': '1'})

    def test_resume_and_schedule_overrides_are_forwarded(self):
        args = self.launch({'GMT_RESUME_RUN': 'previous-run', 'GMT_CHECKPOINT': 'model_500.pt',
                            'GMT_POOL_INTERVAL_ITERATIONS': '125', 'GMT_NATIVE_SYNC_INTERVAL_ITERATIONS': '100',
                            'GMT_NUM_ENVS': '128', 'GMT_MAX_ITERATIONS': '8'})
        for option, expected in (('--resume', 'true'), ('--load_run', 'previous-run'),
                                 ('--checkpoint', 'model_500.pt'), ('--num_envs', '128'), ('--max_iterations', '8')):
            self.assertEqual(args[args.index(option) + 1], expected)
        self.assertIn('env.commands.motion.pool_interval_iterations=125', args)
        self.assertIn('env.commands.motion.native_sync_interval_iterations=100', args)


if __name__ == '__main__':
    unittest.main()
