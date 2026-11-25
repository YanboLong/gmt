"""Collective checkpoint commit, plus strict restart selection.

A model is resumable only once its .complete.json is atomically published.
Sampling checkpoints use the self-contained compressed v2 layout. Legacy
sampling snapshots must be converted offline; model-only v0 resumes remain
supported.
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

CHECKPOINT_FORMAT = 'gmt-checkpoint-v2'
SAMPLING_FORMAT = 'gmt-sampling-v2'


def checkpoint_manifest(model, iteration, world_size, files, sampling, native_base=None, next_iteration=None):
    """Shared manifest specification for collective saves and offline conversion."""
    return {'format': CHECKPOINT_FORMAT, 'iteration': iteration,
            'next_iteration': iteration + int(sampling) if next_iteration is None else next_iteration,
            'world_size': world_size, 'sampling': sampling, 'model': str(model), 'files': files,
            'sampling_format': SAMPLING_FORMAT if sampling else None, 'native_base': native_base}


def _conversion_required(path):
    return ValueError(f'Legacy/incomplete sampling checkpoint {path}: convert the sampling state offline '
                      'to gmt-checkpoint-v2 before training resume; sampling history will not be reset')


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


def fsync_directory(path):
    """Persist directory entries before publishing a checkpoint commit record."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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
    from .compact_sampling import BASE_FILENAME, make_native_base, rank_filename, read_native_base, write_native_base, write_rank_state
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
    published_manifest = None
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

        # Capture each rank exactly once. Rank 0 supplies a lossless shared base;
        # peers store their exact bit differences, never averaged counters.
        state = None
        def capture():
            nonlocal state
            if motion is not None:
                state = motion.sampling_checkpoint_state()
            return bool(state is not None and 'native' in state)
        native_flags = _vote(capture)
        if len(set(native_flags)) != 1:
            raise RuntimeError('Checkpoint native sampling mode differs between ranks')
        native = native_flags[0]
        base_path = stage / 'sampling' / BASE_FILENAME
        base_name = str(Path('motion_pool_state') / path.name / BASE_FILENAME) if native else None
        def write_base():
            if rank == 0 and native:
                write_native_base(make_native_base(state), base_path)
                return {base_name: fingerprint(base_path)}
            return {}
        files = {}
        for records in _vote(write_base):
            files.update(records)

        def write_rank():
            records = {}
            if motion is not None:
                name = rank_filename(rank)
                target = stage / 'sampling' / name
                base = read_native_base(base_path) if native else None
                write_rank_state(state, target, base=base)
                records[str(Path('motion_pool_state') / path.name / name)] = fingerprint(target)
            if rank == 0:
                runner._checkpoint_staging = True
                try:
                    runner.save(str(stage / path.name))
                finally:
                    runner._checkpoint_staging = False
                records[path.name] = fingerprint(stage / path.name)
            return records
        for records in _vote(write_rank):
            files.update(records)
        total = sum(item['size'] for item in files.values())

        def commit():
            nonlocal committed, published_manifest
            if rank != 0:
                return
            manifest = checkpoint_manifest(path.name, runner.current_learning_iteration, world, files,
                                           motion is not None, native_base=base_name)
            published_manifest = manifest
            write_json(stage / 'complete.json', manifest)
            if motion is not None:
                fsync_directory(stage / 'sampling')
                side.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / 'sampling', side)
                published.append(side)
                fsync_directory(side.parent)
            os.replace(stage / path.name, path)
            published.append(path)
            fsync_directory(path.parent)
            # Commit record goes last. No resume selector accepts earlier stages.
            os.replace(stage / 'complete.json', marker)
            committed = True  # A subsequent collective failure must not delete this snapshot.
            fsync_directory(path.parent)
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
            # Covers an interruption immediately after rename, before setting
            # committed above. Only protect this transaction's exact manifest.
            if not committed and published_manifest is not None:
                try:
                    committed = json.loads(marker.read_text()) == published_manifest
                except (OSError, ValueError):
                    pass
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
    from .compact_sampling import BASE_FILENAME, rank_filename
    path = Path(path)
    manifest = json.loads(path.with_name('.' + path.name + '.complete.json').read_text())
    if manifest.get('format') == 'gmt-checkpoint-v1' and manifest.get('sampling'):
        raise _conversion_required(path)
    if manifest.get('format') not in (CHECKPOINT_FORMAT, 'gmt-checkpoint-v1') or manifest.get('model') != path.name:
        raise ValueError(f'Invalid checkpoint commit: {path}')
    world = int(manifest['world_size'])
    if world <= 0:
        raise ValueError('Checkpoint world size must be positive')
    if manifest['sampling'] and world_size is not None and world != world_size:
        raise ValueError('Checkpoint world size differs')
    expected = {path.name}
    if manifest['sampling']:
        if manifest.get('sampling_format') != SAMPLING_FORMAT:
            raise ValueError('Unsupported sampling checkpoint format')
        prefix = Path('motion_pool_state') / path.name
        expected.update(str(prefix / rank_filename(r)) for r in range(world))
        if manifest.get('native_base') is not None:
            if manifest['native_base'] != str(prefix / BASE_FILENAME):
                raise ValueError('Invalid checkpoint native base path')
            expected.add(manifest['native_base'])
    elif manifest.get('native_base') is not None:
        raise ValueError('Model-only checkpoint cannot contain a native base')
    if set(manifest['files']) != expected:
        raise ValueError('Incomplete checkpoint member set')
    for name, info in manifest['files'].items():
        p = path.parent / name
        if p.stat().st_size != info['size'] or (hashes and fingerprint(p) != info):
            raise ValueError(f'Checkpoint member failed verification: {p}')
    return manifest


def validate_legacy(path, world_size):
    """Model-only v0 bootstrap; old sampling snapshots require offline conversion."""
    import torch
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Corrupt bootstrap checkpoint')
    model = torch.load(path, map_location='cpu', weights_only=False)
    required = {'model_state_dict', 'iter'}
    optimizer = 'optimizer_state_dict' in model or {'actor_optimizer_state_dict', 'critic_optimizer_state_dict'} <= model.keys()
    if not required <= model.keys() or not optimizer:
        raise ValueError('Bootstrap lacks full training state')
    if 'motion_pool' in model:
        raise _conversion_required(path)
    return str(path)


def validate_resume_checkpoint(path, world_size=None):
    """All training resume entry points use this gate before loading learning state."""
    path = Path(path)
    if path.with_name('.' + path.name + '.complete.json').exists():
        return validate_complete(path, world_size)
    validate_legacy(path, world_size)
    return None


def read_sampling_checkpoint(path, rank, manifest=None):
    """Decode one fully validated v2 rank; errors must never reset its history."""
    from .compact_sampling import rank_filename, read_native_base, read_rank_state
    path = Path(path)
    if manifest is None:
        manifest = validate_complete(path)
    if manifest.get('format') != CHECKPOINT_FORMAT or not manifest.get('sampling'):
        raise ValueError('Checkpoint has no v2 sampling state')
    if not 0 <= rank < manifest['world_size']:
        raise ValueError('Sampling checkpoint rank is outside the saved world')
    base = read_native_base(path.parent / manifest['native_base']) if manifest.get('native_base') else None
    state = read_rank_state(path.parent / 'motion_pool_state' / path.name / rank_filename(rank), base=base)
    if state.get('rank') != rank:
        raise ValueError('Sampling checkpoint rank payload differs')
    return state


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
    validate_resume_checkpoint(path, world_size)
    return str(path), str(target)
