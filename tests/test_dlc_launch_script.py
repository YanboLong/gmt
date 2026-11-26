r"""用途：
Exercise DLC argument construction and inherited resume-variable isolation
without mounting CPFS or starting workers. Verify YAML/CLI initialization and
resume choices still reach workers after the launcher clears stale variables.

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
import shlex
import subprocess
import sys
import tempfile
import unittest



ROOT = Path(__file__).resolve().parents[1]


class DlcLaunchScriptTests(unittest.TestCase):
    def launch(self, overrides=None, *, cli=(), config=''):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            launcher = root / 'dlc_scripts/launch_a3u_sonic_v1.sh'
            launcher.parent.mkdir()
            launcher.write_bytes((ROOT / 'dlc_scripts/launch_a3u_sonic_v1.sh').read_bytes())
            (root / 'scripts').mkdir()
            (root / 'scripts/train_dlc.py').touch()
            arguments = root / 'args'
            data_config = root / 'config/a3u/training.yaml'
            data_config.parent.mkdir(parents=True)
            data_config.write_text('data: {index: shared.json, datasets: [{path: v1, weight: 1}]}\n' + config)
            (root / 'scripts/_training_config.py').write_bytes((ROOT / 'scripts/_training_config.py').read_bytes())
            capture = root / 'capture.py'
            capture.write_text('import os,sys\nfrom pathlib import Path\n'
                               'assert Path(os.environ["GMT_CODE"]) == Path(__file__).parent\n'
                               'assert not {"GMT_AUTO_RESUME_RUN", "GMT_RESUME_RUN", "GMT_CHECKPOINT", "GMT_INIT_CHECKPOINT"}.intersection(os.environ)\n'
                               'sys.path.insert(0, str(Path(__file__).parent / "scripts"))\n'
                               'from _training_config import expand_training_config\n'
                               'args=sys.argv[2:]\nboundary=args.index("--")\n'
                               'expanded,env,cfg=expand_training_config(args[boundary+1:])\n'
                               'Path(os.environ["GMT_TEST_ARGS"]).write_text("\\n".join(args[:boundary+1]+expanded))\n')
            python = root / 'python'
            python.write_text('#!/usr/bin/env bash\n'
                              'if [[ "$1" == - ]]; then cat >/dev/null; exit 0; fi\n'
                              'if [[ "$1" == */resilient_tee.py ]]; then cat; exit 0; fi\n'
                              f'if [[ "$1" == */_training_config.py ]]; then exec {shlex.quote(sys.executable)} "$@"; fi\n'
                              f'if [[ "$1" == scripts/train_dlc.py ]]; then exec {shlex.quote(sys.executable)} {shlex.quote(str(capture))} "$@"; fi\n')
            python.chmod(0o700)
            env = {key: value for key, value in os.environ.items() if not key.startswith('GMT_')}
            env.update(GMT_CPFS=str(root), GMT_PYTHON=str(python),
                       GMT_RKNN_PYTHON=str(python), GMT_LOGS=str(root / 'logs'),
                       GMT_TEST_ARGS=str(arguments), WORLD_SIZE='4', RANK='0', NPROC_PER_NODE='8',
                       MASTER_ADDR='master', MASTER_PORT='29500')
            env.update(overrides or {})
            subprocess.run(['bash', str(launcher), *cli],
                           env=env, check=True, capture_output=True, text=True)
            return arguments.read_text().splitlines()

    def test_default_native_pool_is_fresh_and_uses_four_node_coordinates(self):
        args = self.launch()
        self.assertEqual(args[args.index('--nnodes') + 1], '4')
        self.assertEqual(args[args.index('--nproc-per-node') + 1], '8')
        self.assertEqual(args[args.index('--num_envs') + 1], '12288')
        self.assertEqual(args[args.index('--resume') + 1], 'false')
        self.assertIn('env.commands.motion.pool_sampling_strategy="s0_native"', args)
        self.assertIn('env.commands.motion.pool_interval_iterations=250', args)
        self.assertIn('env.commands.motion.native_sync_interval_iterations=200', args)
        self.assertFalse(any(a.startswith('env.commands.motion.sampling_config=') for a in args))
        self.assertFalse(any('pool_replacement_fraction' in a or 'pool_resume_replan' in a for a in args))

    def test_auto_resume_uses_job_identity_and_keeps_explicit_resume(self):
        args = self.launch({'GMT_AUTO_RESUME': '1'},
                           config='resume_run: original\ncheckpoint: model_26500.pt\n')
        self.assertEqual(args[args.index('--checkpoint') + 1], 'model_26500.pt')
        self.launch({'GMT_AUTO_RESUME': '1'})

    def test_inherited_run_variables_do_not_replace_yaml_initialization(self):
        args = self.launch({'GMT_CODE': '/missing/old-checkout', 'GMT_AUTO_RESUME_RUN': 'old-auto-run',
                            'GMT_RESUME_RUN': 'old-run', 'GMT_CHECKPOINT': 'model_500.pt',
                            'GMT_INIT_CHECKPOINT': '/old/model_500.pt'},
                           config='init_checkpoint: /models/model_79000\nauto_resume: true\n')
        self.assertEqual(args[args.index('--init_checkpoint') + 1], '/models/model_79000')
        self.assertEqual(args[args.index('--resume') + 1], 'false')
        self.assertNotIn('--load_run', args)

    def test_default_entry_uses_only_one_yaml(self):
        args = self.launch()
        self.assertTrue(args[args.index('--motion_file') + 1].endswith('/config/a3u/training.yaml'))
        self.assertFalse(any(a.startswith('env.commands.motion.sampling_config=') for a in args))

    def test_legacy_configuration_variables_fail_with_migration_message(self):
        for key in ('GMT_MOTION_INDEX', 'GMT_SAMPLING_CONFIG', 'GMT_DATA_CONFIG'):
            with self.subTest(variable=key), self.assertRaises(subprocess.CalledProcessError) as caught:
                self.launch({key: 'old-file'})
            self.assertIn('GMT_TRAINING_CONFIG', caught.exception.stderr)

    def test_explicit_experiment_yaml_is_forwarded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'experiment.yaml'
            path.write_text('data: {index: shared.json, datasets: [{path: v1, weight: 1}]}\nnum_envs: 256\n')
            args = self.launch({'GMT_TRAINING_CONFIG': str(path)})
            self.assertEqual(args[args.index('--motion_file') + 1], str(path))
            self.assertEqual(args[args.index('--num_envs') + 1], '256')

    def test_resume_and_schedule_overrides_are_forwarded(self):
        args = self.launch({'GMT_POOL_INTERVAL_ITERATIONS': '125', 'GMT_NATIVE_SYNC_INTERVAL_ITERATIONS': '100',
                            'GMT_NUM_ENVS': '128', 'GMT_MAX_ITERATIONS': '8'},
                           cli=['--init_checkpoint', '', '--load_run', 'previous-run', '--checkpoint', 'model_500.pt'],
                           config='init_checkpoint: /models/model_79000\n')
        for option, expected in (('--resume', 'true'), ('--load_run', 'previous-run'),
                                 ('--checkpoint', 'model_500.pt'), ('--num_envs', '128'), ('--max_iterations', '8')):
            self.assertEqual(args[args.index(option) + 1], expected)
        self.assertIn('env.commands.motion.pool_interval_iterations=125', args)
        self.assertIn('env.commands.motion.native_sync_interval_iterations=100', args)

    def test_weights_initialization_and_automatic_recovery(self):
        args = self.launch({'GMT_AUTO_RESUME': '1'}, cli=['--init_checkpoint', '/models/model_79000'])
        self.assertEqual(args[args.index('--init_checkpoint') + 1], '/models/model_79000')
        self.assertEqual(args[args.index('--resume') + 1], 'false')
        self.assertNotIn('--load_run', args)
        for conflict, value in (('--load_run', 'old-run'), ('--checkpoint', 'model_500.pt')):
            with self.subTest(conflict=conflict), self.assertRaises(subprocess.CalledProcessError):
                self.launch(cli=['--init_checkpoint', '/models/parent.pt', conflict, value])


if __name__ == '__main__':
    unittest.main()
