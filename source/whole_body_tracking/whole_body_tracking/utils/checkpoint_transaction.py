"""Collective checkpoint commit, plus strict restart selection.

A model is resumable only once its .complete.json is atomically published.
Legacy checkpoints are accepted only as an explicit, verified bootstrap.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid
import zipfile

from .storage_safety import StorageUnavailable, free_bytes, is_storage_full, storage_guard


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(chunk)
    return {'size': Path(path).stat().st_size, 'sha256': h.hexdigest()}


def write_json(path, value):
    with open(path, 'w') as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def torch_write(value, path):
    import torch
    # Python stream preserves errno even when PyTorch's closing exception wraps it.
    with open(path, 'wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _vote(action):
    import torch
    import torch.distributed as dist
    result, error = None, None
    try:
        result = action()
    except Exception as exc:
        error = {'storage': is_storage_full(exc), 'message': f'{type(exc).__name__}: {exc}'}
    reports = [(result, error)]
    if dist.is_initialized():
        reports = [None] * dist.get_world_size()
        with torch.inference_mode(False):
            dist.all_gather_object(reports, (result, error))
    fatal = [e['message'] for _, e in reports if e and not e['storage']]
    if fatal:
        raise RuntimeError('Checkpoint failed on a rank: ' + '; '.join(fatal))
    errors = [e['message'] for _, e in reports if e]
    if errors:
        raise StorageUnavailable('; '.join(errors))
    return [v for v, _ in reports]


def save_checkpoint(runner, path):
    import torch.distributed as dist
    from .distributed import rank_zero_call
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    path = Path(path)
    guard = storage_guard(path.parent)
    motion = runner._motion_pool_command()
    token = rank_zero_call(lambda: uuid.uuid4().hex)
    stage = path.parent / ('.pending-' + path.name + '-' + token)
    side = path.parent / 'motion_pool_state' / path.name
    marker = path.with_name('.' + path.name + '.complete.json')
    published = []
    committed = False
    try:
        def prepare():
            if not guard.ready():
                raise StorageUnavailable('storage retry pending')
            if free_bytes(path.parent) < guard.reserve + int(getattr(runner, '_last_checkpoint_bytes', 2 * 1024**3)):
                raise StorageUnavailable('insufficient space for checkpoint plus reserve')
            if rank == 0:
                stage.mkdir(parents=True)
                (stage / 'sampling').mkdir()
                # A crashed commit may leave uncommitted files at this exact
                # iteration. Quarantine only those files; never a committed set.
                for existing in (path, side):
                    if existing.exists():
                        os.replace(existing, stage / ('orphan-' + ('sampling' if existing == side else 'model')))
        # A repeated final save of an already committed iteration is harmless.
        exists = rank_zero_call(lambda: marker.is_file())
        if exists:
            rank_zero_call(lambda: validate_complete(path, world))
            return True
        _vote(prepare)

        def write_rank():
            records = {}
            if motion is not None:
                name = f'rank_{rank:05d}.pt'
                target = stage / 'sampling' / name
                torch_write(motion.sampling_checkpoint_state(), target)
                records[str(Path('motion_pool_state') / path.name / name)] = fingerprint(target)
            if rank == 0:
                runner._checkpoint_staging = True
                try:
                    runner.save(str(stage / path.name))
                finally:
                    runner._checkpoint_staging = False
                records[path.name] = fingerprint(stage / path.name)
            return records
        files = {}
        for records in _vote(write_rank):
            files.update(records)
        total = sum(item['size'] for item in files.values())

        def commit():
            if rank != 0:
                return
            manifest = {'format': 'gmt-checkpoint-v1', 'iteration': runner.current_learning_iteration,
                        'next_iteration': runner.current_learning_iteration + (motion is not None),
                        'world_size': world, 'sampling': motion is not None, 'model': path.name, 'files': files}
            write_json(stage / 'complete.json', manifest)
            if motion is not None:
                side.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / 'sampling', side)
                published.append(side)
            os.replace(stage / path.name, path)
            published.append(path)
            # Commit record goes last. No resume selector accepts earlier stages.
            os.replace(stage / 'complete.json', marker)
        _vote(commit)
        committed = True
        runner._last_checkpoint_bytes = total
        guard.blocked = False
        return True
    except StorageUnavailable as error:
        guard.fail('collective checkpoint (ALL ranks skip)', error)
        return False
    finally:
        # Cleanup is best effort and must never turn a storage failure into a
        # rank-local exception. Only files created by this transaction are owned.
        if rank == 0:
            if not committed:
                for p in reversed(published):
                    try:
                        shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
                    except OSError as error:
                        print(f'[Storage] temporary checkpoint cleanup deferred: {error}', flush=True)
            try:
                shutil.rmtree(stage)
            except FileNotFoundError:
                pass
            except OSError as error:
                print(f'[Storage] checkpoint staging cleanup deferred: {error}', flush=True)


def validate_complete(path, world_size=None, *, hashes=True):
    path = Path(path)
    manifest = json.loads(path.with_name('.' + path.name + '.complete.json').read_text())
    if manifest.get('format') != 'gmt-checkpoint-v1' or manifest.get('model') != path.name:
        raise ValueError(f'Invalid checkpoint commit: {path}')
    world = int(manifest['world_size'])
    if world_size is not None and world != world_size:
        raise ValueError('Checkpoint world size differs')
    expected = {path.name}
    if manifest['sampling']:
        expected.update(str(Path('motion_pool_state') / path.name / f'rank_{r:05d}.pt') for r in range(world))
    if set(manifest['files']) != expected:
        raise ValueError('Incomplete checkpoint member set')
    for name, info in manifest['files'].items():
        p = path.parent / name
        if p.stat().st_size != info['size'] or (hashes and fingerprint(p) != info):
            raise ValueError(f'Checkpoint member failed verification: {p}')
    return manifest


def validate_legacy(path, world_size):
    """Explicit bootstrap only; never auto-select an uncommitted model."""
    import torch
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt bootstrap checkpoint')
    model = torch.load(path, map_location='cpu', weights_only=False)
    required = {'model_state_dict', 'actor_optimizer_state_dict', 'critic_optimizer_state_dict', 'iter'}
    if not required <= model.keys():
        raise ValueError('Bootstrap lacks full training state')
    if 'motion_pool' in model:
        if model['motion_pool']['world_size'] != world_size:
            raise ValueError('Bootstrap topology differs')
        for rank in range(world_size):
            p = path.parent / 'motion_pool_state' / path.name / f'rank_{rank:05d}.pt'
            with zipfile.ZipFile(p) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f'Corrupt bootstrap sampling state: {p}')
    return str(path)


def resolve_auto_resume(log_root, run_id, bootstrap_run, checkpoint, world_size):
    if not run_id or Path(run_id).name != run_id or run_id in ('.', '..'):
        raise ValueError('GMT_AUTO_RESUME_RUN must be a single stable directory name')
    target = Path(log_root) / run_id
    candidates = []
    for p in target.glob('.model_*.pt.complete.json'):
        match = re.fullmatch(r'\.model_(\d+)\.pt\.complete\.json', p.name)
        if match:
            candidates.append((int(match[1]), p.with_name(p.name[1:-len('.complete.json')])))
    for _, path in sorted(candidates, reverse=True):
        try:
            validate_complete(path, world_size)
            return str(path), str(target)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f'[Resume] Ignore incomplete/corrupt checkpoint {path}: {error}', flush=True)
    if not bootstrap_run or not re.fullmatch(r'model_\d+\.pt', checkpoint or ''):
        raise ValueError('No committed checkpoint: supply explicit GMT_RESUME_RUN and GMT_CHECKPOINT bootstrap')
    if Path(bootstrap_run).name != bootstrap_run:
        raise ValueError('Bootstrap run must be a directory name under experiment root')
    path = Path(log_root) / bootstrap_run / checkpoint
    if path.with_name('.' + path.name + '.complete.json').exists():
        validate_complete(path, world_size)
    else:
        validate_legacy(path, world_size)
    return str(path), str(target)
