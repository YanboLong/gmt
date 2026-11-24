r"""用途：
SwanLab batching, rank-zero runner integration, resume identity and logging failure recovery.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_swanlab_logger.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    error：注入的空间不足、配额不足或 SDK 断连错误。由 pytest 自动枚举，不是 CLI 参数。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
    monkeypatch：pytest 提供的环境变量/函数替换，结束后自动还原；无需命令行传入。
    sdk：假 SwanLab SDK，记录调用并注入故障，不访问云端；无需命令行传入。
    GMT_TEST_SWANLAB_SDK=1：额外运行真实 SDK 离线测试，需 swanlab==0.10.6；默认跳过该项。
    其他用例使用假 SDK，不需要账号，不上传数据。
    条件跳过说明：opt in to real offline SDK test。
    可选依赖缺失时跳过：swanlab。
"""
import argparse
import errno
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from whole_body_tracking.rsl_rl.utils.swanlab_utils import SwanLabSummaryWriter


@pytest.fixture
def sdk(monkeypatch):
    class Run:
        def __init__(self):
            self.logs = []
            self.finished = False
        def log(self, values, step):
            self.logs.append((step, values))
        def finish(self):
            self.finished = True
    calls = []
    def init(**kwargs):
        run = Run()
        calls.append((kwargs, run))
        return run
    fake = SimpleNamespace(init=init, calls=calls)
    monkeypatch.setitem(sys.modules, 'swanlab', fake)
    return fake


def test_batches_integer_steps_without_tensorboard_and_resumes_id(tmp_path, sdk):
    writer = SwanLabSummaryWriter(tmp_path/'experiment'/'stable', cfg={'swanlab_mode': 'offline'})
    writer.log_config({'api_key': 'never-log-this', 'robot': 'a3'}, {}, {}, {})
    writer.add_scalar('Train/reward', torch.tensor(1.5), 26501)
    writer.add_scalar('Storage/last_saved_iteration', 26500, 26501)
    assert not sdk.calls
    writer.flush()
    args, run = sdk.calls[0]
    assert run.logs == [(26501, {'Train/reward': 1.5, 'Storage/last_saved_iteration': 26500.})]
    assert args['resume'] == 'allow' and args['config']['env_cfg'] == {'robot': 'a3'}
    assert not list(tmp_path.rglob('events.out.tfevents.*'))
    alias = SwanLabSummaryWriter(tmp_path/'alias'/'experiment'/'stable')
    assert alias.run_id == writer.run_id
    explicit = SwanLabSummaryWriter(tmp_path/'new', cfg={'swanlab_run_id': 'requested-id'})
    assert explicit.run_id == 'requested-id'
    with pytest.raises(ValueError):
        writer.add_scalar('time', 1, 1.5)
    writer.close()
    assert run.finished


@pytest.mark.parametrize('error', [OSError(errno.ENOSPC, 'disk full'), OSError(errno.EDQUOT, 'quota'), RuntimeError('SDK disconnected')])
def test_failed_batches_are_dropped_and_next_session_recovers(tmp_path, sdk, monkeypatch, error):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    monkeypatch.setenv('GMT_STORAGE_RETRY_SECONDS', '0')
    writer = SwanLabSummaryWriter(tmp_path)
    original = sdk.init
    sdk.init = lambda **kwargs: (_ for _ in ()).throw(error)
    writer.add_scalar('loss', 4, 1)
    writer.flush()
    assert writer.batch == {} and writer.run is None
    sdk.init = original
    writer.retry_at = 0
    writer.add_scalar('loss', 2, 2)
    writer.flush()
    assert sdk.calls[-1][1].logs == [(2, {'loss': 2.})]
    # SDK log and shutdown errors also remain auxiliary.
    writer.run.log = lambda *a, **kw: (_ for _ in ()).throw(error)
    writer.run.finish = lambda: (_ for _ in ()).throw(error)
    writer.add_scalar('loss', 1, 3)
    writer.close()
    assert writer.run is None and writer.batch == {}


def test_cli_config_and_dlc_logger_selection(sdk):
    spec = importlib.util.spec_from_file_location('gmt_cli', Path(__file__).resolve().parents[1]/'scripts/rsl_rl/cli_args.py')
    cli = importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    parser = argparse.ArgumentParser();cli.add_rsl_rl_args(parser)
    args = parser.parse_args(['--logger','swanlab','--log_project_name','a3','--swanlab_mode','offline',
                             '--swanlab_workspace','team','--swanlab_run_id','known','--swanlab_logdir','/tmp/sdk'])
    cfg = cli.update_rsl_rl_cfg(SimpleNamespace(logger='tensorboard'), args)
    assert (cfg.logger,cfg.swanlab_project,cfg.swanlab_mode,cfg.swanlab_run_id)==('swanlab','a3','offline','known')
    from test_dlc_launch_script import DlcLaunchScriptTests
    result = DlcLaunchScriptTests().launch({'GMT_LOGGER':'swanlab','GMT_LOG_PROJECT_NAME':'a3'})
    assert result[result.index('--logger')+1]=='swanlab'
    assert result[result.index('--log_project_name')+1]=='a3'


def test_real_runner_logs_complete_batches_and_rank_one_stays_silent(tmp_path, sdk, monkeypatch):
    from test_nonfinite_rollout_recovery import _runner, _Environment
    env = _Environment();env.bad_steps.clear();env.cfg = {}
    runner = _runner(env);runner.log_dir = str(tmp_path);runner.disable_logs = False
    runner.cfg = {'logger':'swanlab','swanlab_mode':'offline'}
    runner.alg_cfg = {};runner.policy_cfg = {};runner.save_interval = 500;runner.git_status_repos = []
    runner.gpu_world_size = 1;runner.tot_timesteps = 0;runner.tot_time = 0
    runner.alg.policy.action_std = torch.ones(1);runner.alg.learning_rate = .001
    runner._save_training_checkpoint = lambda path: True
    monkeypatch.setattr('whole_body_tracking.rsl_rl.runners.on_policy_runner.store_code_state', lambda *a: [])
    runner.learn(2)
    run = sdk.calls[0][1]
    assert [step for step, _ in run.logs] == [0, 1]
    assert all('Storage/current_iteration' in data and 'Perf/elapsed_time_seconds' in data for _, data in run.logs)
    assert all(not tag.endswith('/time') for _, data in run.logs for tag in data)
    runner.writer.close()
    # Existing distributed disable_logs gate must also apply to the new branch.
    peer = _runner(env);peer.cfg = {'logger':'swanlab'};peer.disable_logs = True
    peer.log_dir = str(tmp_path/'peer');peer.save_interval = 500
    peer._save_training_checkpoint = lambda path: True
    peer.learn(1)
    assert len(sdk.calls) == 1 and peer.writer is None


@pytest.mark.skipif(os.environ.get('GMT_TEST_SWANLAB_SDK') != '1', reason='opt in to real offline SDK test')
def test_real_sdk_offline_records_and_finish(tmp_path, monkeypatch):
    pytest.importorskip('swanlab')
    monkeypatch.setenv('SWANLAB_MODE','offline')
    writer = SwanLabSummaryWriter(tmp_path/'stable', cfg={'swanlab_project':'gmt-offline-test'})
    writer.log_config({}, {}, {}, {})
    writer.add_scalar('Train/mean_reward', 2., 26501)
    writer.flush()
    assert writer.run is not None, 'real SDK init/log failed'
    assert writer.run.id == writer.run_id
    writer.close()
    # Read SDK records back; file existence alone does not prove metric delivery.
    from swanlab.sdk.internal.core_python.store import DataStoreReader
    from swanlab.proto.swanlab.record.v1.record_pb2 import Record
    records = []
    for path in tmp_path.rglob('*.swanlab'):
        reader = DataStoreReader();reader.open(path)
        try:
            while (data := reader.scan()) is not None:
                record = Record();record.ParseFromString(data);records.append(record)
        finally:
            reader.close()
    assert any(r.HasField('scalar') and r.scalar.key == 'Train/mean_reward'
               and r.scalar.step == 26501 and r.scalar.value.number == 2. for r in records)
    assert any(r.HasField('finish') for r in records)
    assert not list(tmp_path.rglob('events.out.tfevents.*'))
