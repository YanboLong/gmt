"""用途：验证权重初始化与完整续训的区别、父模型完整性和 test03 自动恢复。

使用：PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=source/whole_body_tracking
python -m pytest -q tests/test_checkpoint_initialization.py
参数：-q 精简输出，-k 筛选用例，-s 打印日志；tmp_path/monkeypatch 为 pytest
临时目录和故障注入。全部使用 CPU/临时模型；双进程用例需要本机 Gloo socket。
不会启动 DLC、访问远端或修改正式 checkpoint。
"""
import datetime
import errno
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from whole_body_tracking.rsl_rl.modules.normalizer import EmpiricalNormalization
from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from whole_body_tracking.utils import checkpoint_transaction as tx
from whole_body_tracking.utils.checkpoint_initialization import inspect_initial_checkpoint, write_initialization_receipt
from whole_body_tracking.utils.native_motion_sampler import NativeMotionSampler
from whole_body_tracking.utils.compact_sampling import assert_state_equal


def make_runner():
    runner = object.__new__(OnPolicyRunner)
    runner.device = 'cpu'
    runner.current_learning_iteration = 0
    runner.disable_logs = True
    runner.logger_type = 'tensorboard'
    runner.empirical_normalization = True
    runner.obs_normalizer = torch.nn.Identity()
    runner.privileged_obs_normalizer = EmpiricalNormalization(4)
    policy = torch.nn.ModuleDict({'actor': torch.nn.Linear(4, 2), 'critic': torch.nn.Linear(4, 1)})
    runner.alg = SimpleNamespace(policy=policy, rnd=None,
        actor_optimizer=torch.optim.AdamW(policy['actor'].parameters(), lr=2e-5),
        critic_optimizer=torch.optim.AdamW(policy['critic'].parameters(), lr=3e-4),
        learning_rate=2e-5, critic_learning_rate=3e-4,
        extra_state_dict=lambda: {}, load_extra_state_dict=lambda _: None)
    runner.env = SimpleNamespace(common_step_counter=0)
    runner.num_steps_per_env = 24
    return runner


def parent_checkpoint(path):
    source = make_runner()
    inputs = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    normalized = source.privileged_obs_normalizer(inputs)
    loss = source.alg.policy['actor'](inputs).square().mean() + source.alg.policy['critic'](normalized).square().mean()
    loss.backward()
    source.alg.actor_optimizer.step()
    source.alg.critic_optimizer.step()
    source.alg.actor_optimizer.param_groups[0]['lr'] = 1e-5
    source.current_learning_iteration = 79001
    source.save(str(path))
    return source


def test_initialization_retains_weights_normalizers_but_not_optimizer_progress_or_sampler(tmp_path):
    path = tmp_path / 'parent.pt'
    parent = parent_checkpoint(path)
    runner = make_runner()
    catalogue = {'schema': 'gmt-motion-index-v1', 'root': '/unused',
        'datasets': [{'name': 'new-data', 'weight': 1}],
        'motions': [{'path': 'new-data/a.npz', 'dataset': 0, 'frames': 100, 'fps': 50., 'size_bytes': 123}]}
    sampler = NativeMotionSampler(catalogue, rank=0, seed=23)
    initial_sampling = sampler.state_dict()
    runner.env.command_manager = SimpleNamespace(active_terms=['motion'], get_term=lambda _: SimpleNamespace(
        native_sampler=sampler, prepare_iteration=lambda _: False,
        restore_sampling_checkpoint=lambda _: pytest.fail('Must not load parent sampling')))
    rng = torch.get_rng_state().clone()
    evidence = runner.initialize_from_checkpoint(path)
    assert_state_equal(dict(parent.alg.policy.state_dict()), dict(runner.alg.policy.state_dict()))
    assert_state_equal(dict(parent.privileged_obs_normalizer.state_dict()), dict(runner.privileged_obs_normalizer.state_dict()))
    assert_state_equal(initial_sampling, sampler.state_dict())
    assert torch.equal(rng, torch.get_rng_state())
    assert not runner.alg.actor_optimizer.state and not runner.alg.critic_optimizer.state
    assert runner.alg.actor_optimizer.param_groups[0]['lr'] == runner.alg.learning_rate == 2e-5
    assert runner.current_learning_iteration == runner.env.common_step_counter == 0
    assert runner._last_saved_iteration == -1
    assert evidence['source_saved_iteration'] == 79001
    assert evidence['initial_iteration'] == 0
    with pytest.raises(ValueError, match='new runner'):
        runner.initialize_from_checkpoint(path)


@pytest.mark.parametrize('fault', ['shape', 'missing_normalizer', 'nonfinite'])
def test_bad_parent_is_rejected_before_any_model_mutation(tmp_path, fault):
    path = tmp_path / 'parent.pt'
    parent_checkpoint(path)
    state = torch.load(path, weights_only=False)
    if fault == 'shape': state['model_state_dict']['critic.weight'] = torch.zeros(2, 4)
    elif fault == 'missing_normalizer': del state['privileged_obs_norm_state_dict']
    else: state['model_state_dict']['actor.weight'][0, 0] = float('nan')
    torch.save(state, path)
    runner = make_runner()
    before = {k: v.clone() for k, v in runner.alg.policy.state_dict().items()}
    with pytest.raises(ValueError): runner.initialize_from_checkpoint(path)
    assert_state_equal(before, dict(runner.alg.policy.state_dict()))


def test_initialization_reads_only_the_model_of_a_cross_world_bundle(tmp_path):
    bundle = tmp_path / 'model_79000'
    bundle.mkdir()
    path = bundle / 'model_79000.pt'
    parent_checkpoint(path)
    tx.write_json(bundle / 'complete.json', tx.checkpoint_manifest(path.name, 79000, 32,
        {path.name: tx.fingerprint(path), 'rank_00000.pt.gz': {'size': 5, 'sha256': 'unused'}}, True))
    runner = make_runner()
    runner.initialize_from_checkpoint(bundle)
    assert runner.current_learning_iteration == 0
    with path.open('ab') as stream: stream.write(b'changed')
    with pytest.raises(ValueError, match='checksum'):
        inspect_initial_checkpoint(bundle)


@pytest.mark.parametrize('replacement', [False, True], ids=['inplace-write', 'atomic-replace'])
def test_parent_change_between_hash_and_load_cannot_initialize_unverified_weights(tmp_path, monkeypatch, replacement):
    path = tmp_path / 'parent.pt'
    parent = parent_checkpoint(path)
    next_path = tmp_path / 'next.pt'
    different = torch.load(path, weights_only=False)
    different['model_state_dict']['actor.weight'] += 1
    torch.save(different, next_path)
    modified_bytes = next_path.read_bytes()
    runner = make_runner()
    before = {key: value.clone() for key, value in runner.alg.policy.state_dict().items()}
    original_load = torch.load
    loaded = []

    def change_after_hash(stream, *args, **kwargs):
        # A pathname-based torch.load would reopen the new, unverified file.
        assert hasattr(stream, 'read') and hasattr(stream, 'fileno')
        if replacement:
            next_path.replace(path)
        else:
            path.write_bytes(modified_bytes)
        state = original_load(stream, *args, **kwargs)
        loaded.append(state)
        return state

    monkeypatch.setattr(torch, 'load', change_after_hash)
    with pytest.raises(ValueError, match='changed while verifying/loading'):
        runner.initialize_from_checkpoint(path)
    assert len(loaded) == 1  # No duplicate checkpoint deserialization.
    if replacement:
        # The held descriptor still addresses the version whose hash we checked.
        assert_state_equal(dict(parent.alg.policy.state_dict()), dict(loaded[0]['model_state_dict']))
    assert_state_equal(before, dict(runner.alg.policy.state_dict()))
    assert not getattr(runner, '_initialization', None)


def test_auto_initialization_first_launch_then_own_full_resume(tmp_path, monkeypatch):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    parent = tmp_path / 'parent.pt'
    parent_checkpoint(parent)
    selected, target = tx.resolve_auto_resume(tmp_path, 'test03', '', '', 1, initial_checkpoint=parent)
    assert selected is None and target == str(tmp_path / 'test03')
    Path(target).mkdir()
    runner = make_runner()
    evidence = runner.initialize_from_checkpoint(parent)
    write_initialization_receipt(target, evidence)
    assert tx.resolve_auto_resume(tmp_path, 'test03', '', '', 1, initial_checkpoint=parent)[0] is None
    # A real optimizer update gives the child state distinguishable from both
    # parent and fresh initialization; a restart must retain that state.
    runner.alg.policy['actor'](torch.ones(2, 4)).sum().backward()
    runner.alg.actor_optimizer.step()
    runner.current_learning_iteration = 8
    assert tx.save_checkpoint(runner, Path(target) / 'model_8.pt')
    parent.unlink()  # The child must be self-contained even after parent removal.
    selected, _ = tx.resolve_auto_resume(tmp_path, 'test03', '', '', 1, initial_checkpoint=parent)
    restored = make_runner()
    restored.load(selected)
    assert restored.current_learning_iteration == 8
    assert restored.alg.actor_optimizer.state
    assert_state_equal(runner.alg.actor_optimizer.state_dict(), restored.alg.actor_optimizer.state_dict())
    assert restored._initialization == evidence


def test_auto_init_never_rewinds_if_child_checkpoints_are_corrupt(tmp_path, monkeypatch):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    parent = tmp_path / 'parent.pt'
    parent_checkpoint(parent)
    target = tmp_path / 'test03'; target.mkdir()
    runner = make_runner()
    assert tx.save_checkpoint(runner, target / 'model_0.pt')
    (target / 'model_0/model_0.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='refusing to restart'):
        tx.resolve_auto_resume(tmp_path, 'test03', '', '', 1, initial_checkpoint=parent)


def test_initialization_and_resume_bootstrap_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match='cannot be combined'):
        tx.resolve_auto_resume(tmp_path, 'test03', 'old-run', 'model_79000', 32, initial_checkpoint='parent.pt')


def test_changed_parent_before_first_checkpoint_requires_new_run(tmp_path):
    first = tmp_path / 'parent.pt'; parent_checkpoint(first)
    run = tmp_path / 'test03'; run.mkdir()
    write_initialization_receipt(run, inspect_initial_checkpoint(first))
    other = tmp_path / 'other.pt'; parent_checkpoint(other)
    with pytest.raises(ValueError, match='parent differs'):
        tx.resolve_auto_resume(tmp_path, 'test03', '', '', 1, initial_checkpoint=other)


def test_failed_optional_receipt_does_not_publish_partial_json(tmp_path, monkeypatch):
    import os
    target = tmp_path / 'initialization.json'
    target.write_text('{"old": true}')
    def full(*_): raise OSError(errno.ENOSPC, 'injected full storage')
    monkeypatch.setattr(os, 'replace', full)
    with pytest.raises(OSError): write_initialization_receipt(tmp_path, {'new': True})
    assert json.loads(target.read_text()) == {'old': True}
    assert not (tmp_path / 'initialization.json.tmp').exists()


def _failed_rank(rank, root):
    from whole_body_tracking.utils.distributed import all_rank_call
    torch.distributed.init_process_group('gloo', init_method=f'file://{root}/rendezvous',
        rank=rank, world_size=2, timeout=datetime.timedelta(seconds=30))
    try:
        runner = make_runner()
        path = Path(root) / ('parent.pt' if rank == 0 else 'missing.pt')
        with pytest.raises(RuntimeError, match='rank 1: FileNotFoundError'):
            all_rank_call(lambda: runner.initialize_from_checkpoint(path))
    finally:
        torch.distributed.destroy_process_group()


def test_one_rank_initialization_failure_reaches_all_ranks(tmp_path):
    parent_checkpoint(tmp_path / 'parent.pt')
    torch.multiprocessing.spawn(_failed_rank, args=(str(tmp_path),), nprocs=2, join=True)
