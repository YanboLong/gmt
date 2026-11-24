r"""用途：
Offline log tools preserve current and historical metric populations.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_metric_tools.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import contextlib
import csv
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    path = ROOT / 'scripts/supermimic' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'_test_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORT = load_script('export_tensorboard')
SUMMARIZE = load_script('summarize')


def write_csv(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class TensorboardBackfillTests(unittest.TestCase):
    def test_current_protocol_tags_are_authoritative_and_restart_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, output = root / 'run', root / 'events'
            row = dict(iteration=1, phase='policy', mean_reward=8.0, mean_step_reward=.08,
                       mean_action_std=.37, mean_noise_std=.1, world_error_last=.5)
            write_csv(run, [row])
            tags = {'mean_reward': 'Train/mean_reward', 'mean_step_reward': 'Train/mean_step_reward',
                    'mean_action_std': 'Policy/mean_action_std', 'world_error_last': 'Custom/world_3step'}
            (run / 'metrics_protocol.json').write_text(json.dumps({'version': 3, 'tags': tags}))
            output.mkdir()
            exporter = EXPORT.Exporter(output)
            self.assertEqual(exporter.training(run), 1)
            exporter.writer.close()
            events = EventAccumulator(str(output)).Reload()
            self.assertEqual(set(events.Tags()['scalars']), {*tags.values(), 'Train/policy_phase'})
            self.assertAlmostEqual(events.Scalars('Train/mean_reward')[0].value, 8.0)
            self.assertAlmostEqual(events.Scalars('Train/mean_step_reward')[0].value, .08)
            self.assertNotIn('Policy/mean_noise_std', events.Tags()['scalars'])
            restarted = EXPORT.Exporter(output)
            self.assertEqual(restarted.last_train, 1)
            self.assertEqual(restarted.training(run), 0)
            with (run / 'metrics.csv').open('a') as stream:
                stream.write('2,policy,9.0,0.09,0.4,0.1,0.6')
            self.assertEqual(restarted.training(run), 0)
            with (run / 'metrics.csv').open('a') as stream:
                stream.write('\n')
            self.assertEqual(restarted.training(run), 1)
            restarted.writer.close()
            events = EventAccumulator(str(output)).Reload()
            self.assertEqual([event.step for event in events.Scalars('Policy/mean_action_std')], [1, 2])

    def test_historical_v2_noise_is_not_empirical_std_and_imagined_actions_are_labeled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, output = root / 'run', root / 'events'
            write_csv(run, [dict(iteration=1, phase='policy', mean_reward=7, mean_step_reward=.07,
                                 mean_noise_std=.1, action_abs_mean=1.25, world_error_last=.2,
                                 root_position_error=.4,
                                 **{'motion/error_body_pos': .04, 'termination/fallen': .3})])
            (run / 'metrics_protocol.json').write_text(json.dumps({'version': 2, 'world_prediction_window': 4}))
            output.mkdir()
            exporter = EXPORT.Exporter(output)
            self.assertEqual(exporter.training(run), 1)
            exporter.writer.close()
            events = EventAccumulator(str(output)).Reload()
            self.assertAlmostEqual(events.Scalars('Policy/mean_noise_std')[0].value, .1)
            self.assertNotIn('Policy/mean_action_std', events.Tags()['scalars'])
            self.assertNotIn('Policy/action_abs_mean', events.Tags()['scalars'])
            self.assertAlmostEqual(events.Scalars('Imagination/action_abs_mean')[0].value, 1.25)
            self.assertAlmostEqual(events.Scalars('WorldModel/train_scaled_mse_4step')[0].value, .2)
            self.assertAlmostEqual(events.Scalars('Tracking/root_position_error_m')[0].value, .4)
            self.assertNotIn('Tracking/anchor_position_error_m', events.Tags()['scalars'])
            self.assertAlmostEqual(events.Scalars('Metrics/motion/error_body_pos')[0].value, .04)
            self.assertAlmostEqual(events.Scalars('Episode_Termination/fallen')[0].value, .3)

    def test_legacy_reward_keeps_its_step_reward_tag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, output = root / 'run', root / 'events'
            write_csv(run, [dict(iteration=1, phase='world_warmup', reward=.08, episode_length_mean=12)])
            output.mkdir()
            exporter = EXPORT.Exporter(output)
            self.assertEqual(exporter.training(run), 1)
            exporter.writer.close()
            events = EventAccumulator(str(output)).Reload()
            self.assertAlmostEqual(events.Scalars('Train/reward')[0].value, .08)
            self.assertEqual(events.Scalars('Train/episode_length_mean_steps')[0].value, 12)
            self.assertNotIn('Train/mean_reward', events.Tags()['scalars'])

    def test_historical_fallback_imports_neither_torch_nor_simulator(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            code = '''
import importlib.util, pathlib, sys
spec=importlib.util.spec_from_file_location('offline_exporter',sys.argv[1])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
tags=module.metric_tags_for_run(pathlib.Path(sys.argv[2]), ['mean_reward','mean_action_std'])
assert tags['mean_action_std']=='Policy/mean_action_std'
assert 'torch' not in sys.modules
assert 'isaaclab' not in sys.modules
assert 'whole_body_tracking' not in sys.modules
'''
            result = subprocess.run([sys.executable, '-c', code,
                                     str(ROOT / 'scripts/supermimic/export_tensorboard.py'), str(run)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)


class SummaryPopulationTests(unittest.TestCase):
    def summarize(self, rows):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        run, output = root / 'run', root / 'summary'
        write_csv(run, rows)
        with contextlib.redirect_stdout(io.StringIO()):
            SUMMARIZE.summarize([run], output)
        self.assertGreater((output / 'training.png').stat().st_size, 0)
        return json.loads((output / 'summary.json').read_text())

    def base_rows(self):
        return [dict(iteration=i, phase='policy', wall_s=1.1, iteration_s=1,
                     collection_s=.5, world_update_s=.2, policy_update_s=.3,
                     env_steps_per_s=100, failure_fraction=failure, episodes_ended=ended,
                     world_loss=.2, critic_loss=.1)
                for i, failure, ended in ((1, .01, 2.0), (2, 0, 1.0))]

    def test_legacy_collection_episode_lengths_can_be_weighted_by_ended_counts(self):
        rows = self.base_rows()
        for row, length in zip(rows, (10, 40), strict=True):
            row.update(reward=.08, episode_length_mean=length)
        report = self.summarize(rows)
        collection = report['collection']['policy']
        self.assertEqual(collection['mean_ended_episode_length'], 20)
        self.assertEqual(collection['physical_failures'], 1)
        self.assertAlmostEqual(collection['physical_failures_per_ended_episode'], 1 / 3)
        self.assertEqual(report['latest']['reward'], '0.08')
        self.assertIsNone(report['latest']['mean_reward'])

    def test_current_rolling_episode_lengths_are_not_weighted_as_collection_lengths(self):
        rows = self.base_rows()
        for row, length, reward in zip(rows, (10, 90), (3, 12), strict=True):
            row.update(mean_step_reward=.08, mean_reward=reward,
                       mean_episode_length=length, episode_failure_rate=.8, mean_action_std=.4)
        report = self.summarize(rows)
        collection = report['collection']['policy']
        self.assertIsNone(collection['mean_ended_episode_length'])
        self.assertIn('rolling', collection['episode_length_scope'])
        self.assertAlmostEqual(collection['physical_failures_per_ended_episode'], 1 / 3)
        self.assertEqual(report['latest']['mean_step_reward'], '0.08')
        self.assertEqual(report['latest']['mean_reward'], '12')
        self.assertEqual(report['logged_rolling_window_statistics']['mean_episode_length']['mean'], 50)
        self.assertIn('recent completed-episode', report['metric_semantics']['mean_reward'])

    def test_rolling_failure_rate_cannot_reconstruct_collection_failures(self):
        rows = self.base_rows()
        for row in rows:
            row.pop('failure_fraction')
            row.update(mean_reward=8, mean_step_reward=.08, mean_episode_length=100,
                       episode_failure_rate=.8, mean_noise_std=.1)
        report = self.summarize(rows)
        self.assertIsNone(report['collection']['policy'])
        self.assertIsNone(report['latest']['mean_action_std'])
        self.assertEqual(report['latest']['mean_noise_std'], '0.1')
        self.assertIn('not empirical', report['metric_semantics']['mean_noise_std'])


if __name__ == '__main__':
    unittest.main()
