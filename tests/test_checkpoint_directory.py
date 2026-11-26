"""用途：验证可见 checkpoint 目录、旧格式整理、自动续训和离线导出路径。

使用：PYTHONPATH=source/whole_body_tracking python -m pytest -q tests/test_checkpoint_directory.py
参数：-q 精简输出；-k 按名称筛选；-s 显示日志。tmp_path/monkeypatch 由 pytest
提供隔离文件和故障注入；native 测试原生/覆盖采样；delete 控制是否清理旧布局。
只使用 CPU 和临时目录，不操作远端、正式模型或训练数据。
"""
import errno
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from test_checkpoint_conversion import make_checkpoint, convert, codec, transaction


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('delete', [False, True])
def test_bundle_conversion_preserves_learning_and_every_rank(tmp_path, native, delete):
    model, states = make_checkpoint(tmp_path / 'run', native=native)
    raw = model.read_bytes()
    result = convert.convert_checkpoint(model, delete_originals=delete)
    bundled = Path(result['model'])
    assert bundled == model.parent / model.stem / model.name
    assert bundled.read_bytes() == raw
    assert not any(p.name.startswith('.') for p in bundled.parent.iterdir())
    assert (bundled.parent / 'complete.json').is_file()
    for rank, state in enumerate(states):
        codec.assert_state_equal(state, transaction.read_sampling_checkpoint(bundled.parent, rank))
    assert model.exists() != delete
    assert transaction.model_path(model) == bundled
    assert convert.convert_checkpoint(bundled.parent, verify_only=True)['status'] == 'verified'
    # Repeat the cleanup after an earlier retain-originals conversion.
    convert.convert_checkpoint(bundled, delete_originals=True)
    assert not model.exists()
    assert not model.with_name('.' + model.name + '.complete.json').exists()
    assert not (model.parent / 'motion_pool_state').exists()
    assert convert.convert_checkpoint(bundled, delete_originals=True)['deleted_old_bytes'] == 0


def test_migrate_already_converted_checkpoint_without_reencoding(tmp_path, monkeypatch):
    model, _ = make_checkpoint(tmp_path / 'run')
    convert._convert_flat_checkpoint(model, delete_originals=True)
    def forbidden(*args, **kwargs):
        raise AssertionError('Already compressed state must not be encoded again')
    monkeypatch.setattr(codec, 'write_rank_state', forbidden)
    result = convert.convert_checkpoint(model, delete_originals=True)
    convert.verify_new(Path(result['model']))


def test_training_v2_without_conversion_receipt_can_be_bundled_and_audited(tmp_path):
    model, states = make_checkpoint(tmp_path / 'run')
    convert._convert_flat_checkpoint(model, delete_originals=True)
    marker = transaction.manifest_path(model)
    manifest = json.loads(marker.read_text())
    del manifest['conversion']
    marker.write_text(json.dumps(manifest))
    assert convert.convert_checkpoint(model, verify_only=True)['status'] == 'verified'
    bundled = Path(convert.convert_checkpoint(model, delete_originals=True)['model'])
    assert convert.convert_checkpoint(bundled.parent, verify_only=True)['status'] == 'verified'
    codec.assert_state_equal(states[1], transaction.read_sampling_checkpoint(bundled, 1))


def test_bundle_is_portable_without_any_neighbor(tmp_path):
    model, states = make_checkpoint(tmp_path / 'run')
    bundled = Path(convert.convert_checkpoint(model, delete_originals=True)['model'])
    target = tmp_path / 'copy' / bundled.parent.name
    shutil.copytree(bundled.parent, target)
    shutil.rmtree(model.parent)
    for rank, state in enumerate(states):
        codec.assert_state_equal(state, transaction.read_sampling_checkpoint(target, rank))


@pytest.mark.parametrize('failure', ['before_publish', 'after_publish', 'during_cleanup'])
def test_layout_migration_interruption_is_recoverable(tmp_path, monkeypatch, failure):
    model, states = make_checkpoint(tmp_path / 'run')
    convert._convert_flat_checkpoint(model, delete_originals=True)
    replace = convert.os.replace
    unlink = Path.unlink
    destination = model.parent / model.stem
    def interrupted_replace(source, target):
        if Path(target) == destination and failure == 'before_publish':
            raise OSError(errno.ENOSPC, 'injected')
        replace(source, target)
        if Path(target) == destination and failure == 'after_publish':
            raise RuntimeError('injected')
    def interrupted_unlink(path, *args, **kwargs):
        if path == model and failure == 'during_cleanup':
            raise OSError(errno.ENOSPC, 'injected')
        unlink(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(convert.os, 'replace', interrupted_replace)
        patch.setattr(Path, 'unlink', interrupted_unlink)
        with pytest.raises((OSError, RuntimeError), match='injected'):
            convert.convert_checkpoint(model, delete_originals=True)
    # One layout remains valid at every interruption point; retry finishes safely.
    result = convert.convert_checkpoint(model, delete_originals=True)
    codec.assert_state_equal(states[1], transaction.read_sampling_checkpoint(Path(result['model']), 1))


def save_model(root, step, monkeypatch):
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    runner = SimpleNamespace(current_learning_iteration=step, _motion_pool_command=lambda: None,
        save=lambda p: transaction.torch_write({'model_state_dict': {}, 'optimizer_state_dict': {}, 'iter': step}, p))
    assert transaction.save_checkpoint(runner, root / f'model_{step}.pt')
    return root / f'model_{step}' / f'model_{step}.pt'


def test_resume_discovery_and_export_accept_directories(tmp_path, monkeypatch):
    from whole_body_tracking.utils.checkpoint_paths import get_checkpoint_path, run_directory
    from test_sonic_export_metadata import export
    run = tmp_path / 'rsl_rl' / 'experiment' / 'run'; run.mkdir(parents=True)
    first = save_model(run, 9, monkeypatch)
    latest = save_model(run, 10, monkeypatch)
    assert get_checkpoint_path(run.parent, 'run', 'model_.*.pt') == str(latest)
    for spelling in ('model_10', 'model_10.pt', 'model_10/model_10.pt'):
        assert get_checkpoint_path(run.parent, 'run', spelling) == str(latest)
    assert export._resolve_checkpoint_path(str(latest.parent), '', None, None, None) == str(latest)
    assert export._resolve_checkpoint_path(None, str(tmp_path), 'experiment', 'run', None) == str(latest)
    assert run_directory(latest) == run
    selected, _ = transaction.resolve_auto_resume(run.parent, 'run', '', '', 32)
    assert selected == str(latest)
    latest.write_bytes(b'corrupt')
    selected, _ = transaction.resolve_auto_resume(run.parent, 'run', '', '', 32)
    assert selected == str(first)
    # A directory that contains a model without a commit cannot be resumed.
    (first.parent / 'complete.json').unlink()
    with pytest.raises(FileNotFoundError):
        transaction.validate_resume_checkpoint(first, 1)


def test_successful_save_calls_export_with_existing_model(tmp_path, monkeypatch):
    from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner
    monkeypatch.setenv('GMT_STORAGE_RESERVE_GB', '0')
    paths = []
    runner = SimpleNamespace(log_dir=str(tmp_path), disable_logs=False, current_learning_iteration=4,
        _motion_pool_command=lambda: None, _after_checkpoint=lambda p: paths.append(p),
        save=lambda p: transaction.torch_write({'iter': 4}, p))
    assert OnPolicyRunner._save_training_checkpoint(runner, str(tmp_path / 'model_4.pt'))
    assert paths == [str(tmp_path / 'model_4/model_4.pt')]
    assert Path(paths[0]).is_file()


def test_unconverted_and_converted_layouts_can_coexist(tmp_path):
    old, _ = make_checkpoint(tmp_path / 'run', step=10)
    new, _ = make_checkpoint(tmp_path / 'run', step=20)
    convert._convert_flat_checkpoint(old, delete_originals=True)
    bundled = Path(convert.convert_checkpoint(new, delete_originals=True)['model'])
    assert set(convert.discover([old.parent])) == {old, bundled}
    transaction.validate_resume_checkpoint(old, 2)
    transaction.validate_resume_checkpoint(bundled.parent, 2)
