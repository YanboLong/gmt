r"""用途：
Disk-full fault injection, collective commit/recovery, strict restart selection.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_storage_recovery.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    code：注入的写盘 errno：ENOSPC 空间不足、EDQUOT 配额耗尽。由 pytest 自动枚举，不是 CLI 参数。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
    monkeypatch：pytest 提供的环境变量/函数替换，结束后自动还原；无需命令行传入。
    分布式用例使用 CPU/Gloo 子进程，需要允许本机 socket；不启动 DLC。
"""
import datetime
import errno
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from whole_body_tracking.utils import checkpoint_transaction as transaction
from whole_body_tracking.utils.storage_safety import StorageGuard, ResilientSummaryWriter, is_storage_full


def full():
    raise OSError(errno.ENOSPC, 'injected full storage')


@pytest.mark.parametrize('code', [errno.ENOSPC, errno.EDQUOT])
def test_auxiliary_storage_pause_and_recovery(tmp_path, monkeypatch, code):
    monkeypatch.setenv('GMT_STORAGE_RETRY_SECONDS', '0')
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    guard = StorageGuard(tmp_path)
    def fail():
        raise OSError(code, 'injected')
    assert not guard.run('CSV', fail)
    assert guard.blocked
    assert guard.run('CSV', lambda: (tmp_path/'recovered').write_text('ok'))
    assert not guard.blocked
    with pytest.raises(PermissionError):
        guard.run('CSV', lambda: (_ for _ in ()).throw(PermissionError(errno.EACCES, 'not a full disk')))


def test_wrapped_torch_storage_error():
    try:
        try:
            full()
        finally:
            raise RuntimeError('unexpected pos from archive close')
    except Exception as exc:
        assert is_storage_full(exc)
    assert not is_storage_full(RuntimeError('CUDA out of memory'))


def test_async_writer_recreated_not_reused(tmp_path, monkeypatch):
    monkeypatch.setenv('GMT_STORAGE_RETRY_SECONDS', '0')
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    created = []
    class Writer:
        def __init__(self):
            self.failed = not created
            self.values = []
            created.append(self)
        def add_scalar(self, *args):
            if self.failed: full()
            self.values.append(args)
        def close(self):
            if self.failed: full()
        def flush(self): pass
    writer = ResilientSummaryWriter(Writer, StorageGuard(tmp_path))
    assert not writer.add_scalar('loss', 1, 1)
    assert writer.add_scalar('loss', 2, 2)
    assert len(created) == 2 and created[1].values == [('loss',2,2)]


def _worker(rank, root, rendezvous):
    from whole_body_tracking.utils import compact_sampling
    os.environ['GMT_STORAGE_RESERVE_GB']='0'
    os.environ['GMT_STORAGE_RETRY_SECONDS']='0'
    torch.distributed.init_process_group('gloo',init_method=f'file://{rendezvous}',rank=rank,world_size=2,
                                        timeout=datetime.timedelta(seconds=30))
    try:
        root=Path(root)
        parameter=torch.nn.Parameter(torch.ones(1)); optimizer=torch.optim.SGD([parameter],lr=.1)
        def state():
            return {'format':'native-ragged-v1','rank':rank,'tensor':parameter.detach().clone(),
                    'contract':{'world_size':2},
                    'native':{'format':'s0-native-v1','configuration':{'rank':rank,'seed':42},
                              'visits':torch.tensor([1.,2.+rank,3.]),'failures':torch.tensor([1.,2.,1.+rank]),
                              'generator':torch.Generator().manual_seed(rank).get_state()}}
        command=SimpleNamespace(sampling_checkpoint_state=state)
        runner=SimpleNamespace(current_learning_iteration=10,_motion_pool_command=lambda:command,
                               save=lambda p:transaction.torch_write({'iter':11,'weight':parameter.detach().clone()},p))
        path=root/'model_10.pt';original=compact_sampling.write_rank_state
        with patch.object(compact_sampling,'write_native_base',side_effect=lambda *args:full()):
            assert not transaction.save_checkpoint(runner,path)
        assert not path.exists() and not (root/'.model_10.pt.complete.json').exists()
        def fail_one(value,p,**kwargs):
            if rank==1:full()
            return original(value,p,**kwargs)
        with patch.object(compact_sampling,'write_rank_state',side_effect=fail_one):
            assert not transaction.save_checkpoint(runner,path)
        assert not path.exists() and not (root/'.model_10.pt.complete.json').exists()
        # A real optimizer update still works on ALL ranks after the failed save.
        parameter.square().sum().backward();optimizer.step();optimizer.zero_grad()
        assert parameter.item()<1
        assert transaction.save_checkpoint(runner,path)
        transaction.validate_complete(path,2)
        compact_sampling.assert_state_equal(state(),transaction.read_sampling_checkpoint(path,rank))
        torch.distributed.barrier()
        runner.current_learning_iteration=11
        next_path=root/'model_11.pt';replace=os.replace
        def fail_commit(a,b):
            if Path(b).name == 'model_11':full()
            return replace(a,b)
        with patch.object(transaction.os,'replace',side_effect=fail_commit):
            assert not transaction.save_checkpoint(runner,next_path)
        torch.distributed.barrier()
        assert not next_path.exists()
        transaction.validate_complete(path,2) # old recovery point survived
        assert transaction.save_checkpoint(runner,next_path)
        transaction.validate_complete(next_path,2)
        torch.distributed.barrier()
        # Corrupt newest completed model; restart must fall back to previous.
        if rank==0:
            transaction.model_path(next_path).write_bytes(b'partial')
            selected,log=transaction.resolve_auto_resume(root.parent,root.name,'','',2)
            assert selected==str(transaction.model_path(path))
        torch.distributed.barrier()
        # Rerunning after rollback reaches this occupied, corrupt iteration.
        # All ranks skip together, then a later iteration saves successfully.
        assert not transaction.save_checkpoint(runner,next_path)
        assert transaction.model_path(next_path).read_bytes()==b'partial'
        runner.current_learning_iteration=12
        assert transaction.save_checkpoint(runner,root/'model_12.pt')
        transaction.validate_complete(root/'model_12.pt',2)
        torch.distributed.barrier()
        if rank==0:
            (root/'result.json').write_text(json.dumps({'rank_failure_recovered':True,'commit_failure_recovered':True,
                                                      'corrupt_target_collectively_skipped':True}))
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_failure_does_not_strand_workers_and_restart_ignores_partial(tmp_path):
    root=tmp_path/'run';root.mkdir()
    context=torch.multiprocessing.spawn(_worker,args=(str(root),str(tmp_path/'rendezvous')),nprocs=2,join=False)
    deadline=time.monotonic()+70
    try:
        while not context.join(timeout=1):
            assert time.monotonic()<deadline,'collective save hung'
    finally:
        for process in context.processes:
            if process.is_alive():process.terminate()
        for process in context.processes:process.join(timeout=5)
    assert json.loads((root/'result.json').read_text())['commit_failure_recovered']
    assert json.loads((root/'result.json').read_text())['corrupt_target_collectively_skipped']


@pytest.mark.parametrize('damage', ['bad_manifest', 'bad_manifest_type', 'no_manifest', 'bad_model'])
def test_occupied_corrupt_checkpoint_is_preserved_and_next_iteration_can_save(tmp_path, monkeypatch, capsys, damage):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    runner=SimpleNamespace(current_learning_iteration=10, _motion_pool_command=lambda:None,
        save=lambda p:transaction.torch_write({'iter':runner.current_learning_iteration, 'weight':torch.ones(2)},p))
    path=tmp_path/'model_10.pt'
    assert transaction.save_checkpoint(runner,path)
    destination=transaction.model_path(path).parent
    marker=destination/'complete.json'
    if damage=='bad_manifest': marker.write_text('{partial')
    elif damage=='bad_manifest_type': marker.write_text('null')
    elif damage=='no_manifest': marker.unlink()
    else: transaction.model_path(path).write_bytes(b'partial')
    before={p.name:p.read_bytes() for p in destination.iterdir()}
    assert not transaction.save_checkpoint(runner,path)
    assert {p.name:p.read_bytes() for p in destination.iterdir()}==before
    assert 'ALL ranks skip occupied invalid target' in capsys.readouterr().out
    assert not list(tmp_path.glob('pending-*'))
    runner.current_learning_iteration=11
    assert transaction.save_checkpoint(runner,tmp_path/'model_11.pt')
    transaction.validate_complete(tmp_path/'model_11.pt',1)
    assert {p.name:p.read_bytes() for p in destination.iterdir()}==before


def test_complete_checkpoint_duplicate_save_does_not_rewrite_or_need_free_space(tmp_path, monkeypatch):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    runner=SimpleNamespace(current_learning_iteration=10, _motion_pool_command=lambda:None,
        save=lambda p:transaction.torch_write({'iter':10, 'weight':torch.ones(2)},p))
    path=tmp_path/'model_10.pt'
    assert transaction.save_checkpoint(runner,path)
    destination=transaction.model_path(path).parent
    before={p.name:p.read_bytes() for p in destination.iterdir()}
    runner.save=lambda _:pytest.fail('A complete checkpoint must not be rewritten')
    monkeypatch.setattr(transaction,'free_bytes',lambda _:0)
    assert transaction.save_checkpoint(runner,path)
    assert {p.name:p.read_bytes() for p in destination.iterdir()}==before


@pytest.mark.parametrize('phase', ['prepare', 'serialization'])
def test_target_appearing_before_publication_is_preserved(tmp_path, monkeypatch, phase):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    destination=tmp_path/'model_10'
    def occupy():
        destination.mkdir()
        (destination/'keep.txt').write_text('external content')
    def save(path):
        transaction.torch_write({'iter':10, 'weight':torch.ones(2)},path)
        if phase=='serialization': occupy()
    if phase=='prepare':
        original=transaction.free_bytes
        def free_bytes(path):
            occupy()
            return original(path)
        monkeypatch.setattr(transaction,'free_bytes',free_bytes)
    runner=SimpleNamespace(current_learning_iteration=10, _motion_pool_command=lambda:None,save=save)
    assert not transaction.save_checkpoint(runner,tmp_path/'model_10.pt')
    assert list(destination.iterdir())==[destination/'keep.txt']
    assert (destination/'keep.txt').read_text()=='external content'
    assert not list(tmp_path.glob('pending-*'))


def test_explicit_legacy_bootstrap_and_stable_run(tmp_path):
    old=tmp_path/'old';old.mkdir()
    torch.save({'model_state_dict':{},'actor_optimizer_state_dict':{},'critic_optimizer_state_dict':{},'iter':26501},old/'model_26500.pt')
    selected,run=transaction.resolve_auto_resume(tmp_path,'stable','old','model_26500.pt',32)
    assert selected==str(old/'model_26500.pt') and run==str(tmp_path/'stable')
    with pytest.raises(ValueError):transaction.resolve_auto_resume(tmp_path,'../escape','old','model_26500.pt',32)
    with pytest.raises(ValueError):transaction.resolve_auto_resume(tmp_path,'stable','','model_.*.pt',32)


def test_old_sampling_bootstrap_requires_conversion_but_old_v0_optimizer_remains_supported(tmp_path):
    path=tmp_path/'model_1.pt'
    state={'model_state_dict':{},'optimizer_state_dict':{},'iter':2}
    torch.save(state,path)
    assert transaction.validate_resume_checkpoint(path,8) is None
    state['motion_pool']={'world_size':8}
    torch.save(state,path)
    with pytest.raises(ValueError,match='convert the sampling state offline'):
        transaction.validate_resume_checkpoint(path,8)
    marker=path.with_name('.'+path.name+'.complete.json')
    marker.write_text(json.dumps({'format':'gmt-checkpoint-v1','sampling':True,'model':path.name}))
    with pytest.raises(ValueError,match='convert the sampling state offline'):
        transaction.validate_resume_checkpoint(path,8)


def test_v2_manifest_requires_every_rank_and_rejects_external_base(tmp_path,monkeypatch):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB','0')
    command=SimpleNamespace(sampling_checkpoint_state=lambda:{'rank':0,'saved':True})
    runner=SimpleNamespace(current_learning_iteration=1,_motion_pool_command=lambda:command,
        save=lambda p:transaction.torch_write({'model_state_dict':{},'iter':2,'motion_pool':{}},p))
    path=tmp_path/'model_1.pt'
    assert transaction.save_checkpoint(runner,path)
    manifest=transaction.validate_complete(path,1)
    assert manifest['format']=='gmt-checkpoint-v2'
    assert manifest['sampling_format']=='gmt-sampling-v2'
    assert manifest['native_base'] is None
    assert transaction.read_sampling_checkpoint(path,0)['saved']
    marker=transaction.manifest_path(path)
    bad=dict(manifest,native_base='../other_checkpoint/native_base.pt.gz')
    marker.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='base path'):
        transaction.validate_complete(path,1)
    missing=dict(manifest,files={path.name:manifest['files'][path.name]})
    marker.write_text(json.dumps(missing))
    with pytest.raises(ValueError,match='member set'):
        transaction.validate_complete(path,1)


@pytest.mark.parametrize('failure',['after_marker_rename','after_commit_vote'])
def test_published_checkpoint_survives_post_commit_failure(tmp_path,monkeypatch,failure):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB','0')
    command=SimpleNamespace(sampling_checkpoint_state=lambda:{'rank':0,'saved':True})
    runner=SimpleNamespace(current_learning_iteration=1,_motion_pool_command=lambda:command,
        save=lambda p:transaction.torch_write({'model_state_dict':{},'iter':2,'motion_pool':{}},p))
    path=tmp_path/'model_1.pt'
    replace=transaction.os.replace
    vote=transaction._vote
    def replace_then_fail(source,target):
        replace(source,target)
        if Path(target).name == 'model_1':
            raise RuntimeError('injected after marker publication')
    def vote_then_fail(action):
        result=vote(action)
        if action.__name__=='commit':
            raise RuntimeError('injected after commit collective')
        return result
    if failure=='after_marker_rename':
        monkeypatch.setattr(transaction.os,'replace',replace_then_fail)
    else:
        monkeypatch.setattr(transaction,'_vote',vote_then_fail)
    with pytest.raises(RuntimeError,match='injected after'):
        transaction.save_checkpoint(runner,path)
    transaction.validate_complete(path,1)
    assert transaction.read_sampling_checkpoint(path,0)['saved']


def test_runner_keeps_updates_and_backfills_checkpoint_after_disk_recovers(tmp_path, monkeypatch):
    from test_nonfinite_rollout_recovery import _runner, _Environment
    env=_Environment();env.bad_steps=set()
    runner=_runner(env);runner.log_dir=str(tmp_path);runner.disable_logs=False
    runner.writer=SimpleNamespace();runner.logger_type='tensorboard'
    runner.save_interval=1;runner.git_status_repos=[]
    logged=[];runner.log=lambda locs:logged.append(locs['it'])
    runner.save=lambda p:transaction.torch_write({'iter':runner.current_learning_iteration},p)
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB','0')
    monkeypatch.setenv('GMT_STORAGE_RETRY_SECONDS','0')
    monkeypatch.setenv('GMT_STORAGE_RETRY_ITERATIONS','1')
    original=transaction.torch_write;calls=0
    def intermittent_save(value,p):
        nonlocal calls
        calls+=1
        if calls<=2:full()
        original(value,p)
    import builtins
    real_open=builtins.open;csv_failures=0
    def intermittent_open(path,*args,**kwargs):
        nonlocal csv_failures
        if str(path).endswith('iteration_timings.csv') and csv_failures<1:
            csv_failures+=1;full()
        return real_open(path,*args,**kwargs)
    with patch.object(transaction,'torch_write',side_effect=intermittent_save), \
         patch('builtins.open',side_effect=intermittent_open), \
         patch('whole_body_tracking.rsl_rl.runners.on_policy_runner.store_code_state',return_value=[]):
        runner.learn(5)
    assert runner.alg.updates==5 and logged==list(range(5))
    assert not runner._checkpoint_pending and runner._last_saved_iteration==4
    assert not (tmp_path/'model_0.pt').exists()
    transaction.validate_complete(tmp_path/'model_4.pt',1)


def test_event_tail_repair_preserves_every_complete_record(tmp_path):
    import struct
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
    from whole_body_tracking.utils.storage_safety import repair_event_tail
    def record(value):
        head=struct.pack('<Q',len(value))
        return head+struct.pack('<I',masked_crc32c(head))+value+struct.pack('<I',masked_crc32c(value))
    first,second=record(b'first'),record(b'already-visible-after-flush')
    path=tmp_path/'events.out.tfevents.test'
    path.write_bytes(first+second+record(b'incomplete')[:-3])
    repair_event_tail(path,len(first))
    assert path.read_bytes()==first+second
    repair_event_tail(path)
    assert path.read_bytes()==first+second


def test_console_keeps_dlc_stdout_when_file_is_full():
    import subprocess,sys
    tool=Path(__file__).resolve().parents[1]/'tools/resilient_tee.py'
    result=subprocess.run([sys.executable,str(tool),'/dev/full'],input=b'iteration 26501\niteration 26502\n',
                          capture_output=True,timeout=10)
    assert result.returncode==0
    assert b'iteration 26501\niteration 26502\n' in result.stdout
    assert b'writes paused' in result.stdout
    assert b'Warp' not in result.stderr


def test_stable_run_resume_purges_unsaved_tensorboard_future(tmp_path, monkeypatch):
    from torch.utils.tensorboard import SummaryWriter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from test_nonfinite_rollout_recovery import _runner, _Environment
    previous=SummaryWriter(str(tmp_path))
    for step in (0,1,2):previous.add_scalar('test/reward',step,step)
    previous.close()
    runner=_runner(_Environment());runner.env.bad_steps=set()
    runner.log_dir=str(tmp_path);runner.disable_logs=False;runner.writer=None
    runner.current_learning_iteration=1;runner.git_status_repos=[];runner.save_interval=500
    runner.log=lambda locs:runner.writer.add_scalar('test/reward',99,locs['it'])
    runner.save=lambda p:transaction.torch_write({'iter':runner.current_learning_iteration},p)
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB','0')
    monkeypatch.setenv('GMT_AUTO_RESUME','1')
    with patch('whole_body_tracking.rsl_rl.runners.on_policy_runner.store_code_state',return_value=[]):
        runner.learn(2) # Total target, one update after restoring step 1.
    runner.writer.close()
    assert runner.alg.updates==1
    events=EventAccumulator(str(tmp_path)).Reload().Scalars('test/reward')
    assert [(e.step,e.value) for e in events]==[(0,0.),(1,99.)]
