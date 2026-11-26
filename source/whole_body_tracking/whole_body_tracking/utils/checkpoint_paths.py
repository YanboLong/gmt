"""Checkpoint directory names and discovery; no simulation or torch imports."""
from pathlib import Path
import re


def model_path(path):
    """Accept a bundle, its model file, or the historical run/model_N.pt spelling."""
    path = Path(path)
    if path.is_dir():
        return path / (path.name + '.pt')
    if path.suffix == '.pt' and not is_bundle(path):
        bundled = path.parent / path.stem / path.name
        if bundled.exists() and (not path.exists() or (bundled.parent / 'complete.json').is_file()):
            return bundled
    return path


def is_bundle(path):
    path = Path(path)
    return path.suffix == '.pt' and path.parent.name == path.stem


def manifest_path(path):
    path = model_path(path)
    return path.parent / 'complete.json' if is_bundle(path) else path.with_name('.' + path.name + '.complete.json')


def run_directory(path):
    path = model_path(path)
    return path.parent.parent if is_bundle(path) else path.parent


def checkpoint_candidates(run):
    """Discover flat models and published bundles, excluding staging directories."""
    run = Path(run)
    paths = {p.name: p for p in run.glob('model_*.pt') if p.is_file()}
    for directory in run.glob('model_*'):
        if directory.is_dir() and (directory / 'complete.json').is_file():
            path = directory / (directory.name + '.pt')
            if path.is_file():
                paths[path.name] = path  # Prefer the bundle during an offline migration.
    return list(paths.values())


def get_checkpoint_path(log_root, load_run='.*', checkpoint='model_.*.pt'):
    """Resolve existing CLI regexes, or an explicit model_N directory name."""
    runs = sorted(p for p in Path(log_root).iterdir() if p.is_dir() and re.fullmatch(load_run or '.*', p.name))
    for run in reversed(runs):
        matches = [p for p in checkpoint_candidates(run)
                   if re.fullmatch(checkpoint, p.name) or re.fullmatch(checkpoint, p.stem)
                   or checkpoint == f'{p.stem}/{p.name}']
        if matches:
            return str(max(matches, key=lambda p: p.name.zfill(32)))
    raise ValueError(f'No checkpoints under {log_root} matching run={load_run!r}, checkpoint={checkpoint!r}')
