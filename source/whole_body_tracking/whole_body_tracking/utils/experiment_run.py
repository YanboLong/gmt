"""Timestamp new experiments and bind a DLC job to its own recoverable run.

Call only on rank zero and broadcast the returned pair. The registry binds an
explicit launch identity, never the newest directory sharing an experiment name.
This module does not import the simulator or initialize a process group.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import tempfile
from zoneinfo import ZoneInfo

from .checkpoint_initialization import inspect_initial_checkpoint
from .checkpoint_paths import checkpoint_candidates, model_path
from .checkpoint_transaction import fsync_directory, validate_complete, validate_resume_checkpoint, write_json


_FORMAT = "gmt-experiment-launch-v1"
_BEIJING = ZoneInfo("Asia/Shanghai")
_CORRUPT = (OSError, ValueError, KeyError, TypeError, AttributeError)


def _name(value, label, *, empty=False):
    if not isinstance(value, str) or (not value and not empty):
        raise ValueError(f"{label} must be a directory name")
    if value in {".", ".."} or any(c in value for c in "/\\") or any(ord(c) < 32 for c in value):
        raise ValueError(f"{label} must be a single directory name")
    return value


def _launch_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", value):
        raise ValueError("launch_id must contain only letters, digits, '.', '_' and '-'")
    return value


def dlc_launch_id(environ=None, hostname=None):
    """Find a job-stable identity; local/manual launches have no implicit binding."""
    env = os.environ if environ is None else environ
    for key in ("GMT_LAUNCH_ID", "DLC_JOB_ID", "PAI_DLC_JOB_ID", "PAI_JOB_ID"):
        value = env.get(key)
        if value:
            return _launch_name(value)
    host = hostname if hostname is not None else env.get("HOSTNAME") or socket.gethostname()
    match = re.fullmatch(r"(dlc[A-Za-z0-9]+)-(?:master|worker|aimaster)-\d+", str(host).split(".")[0])
    return match[1] if match else None


def _run_path(root, name):
    name = _name(name, "run directory")
    path = root / name
    if path.resolve().parent != root:
        raise ValueError("Run directory must remain directly under log_root")
    return path


def _latest_complete(run, world_size):
    candidates = []
    for path in checkpoint_candidates(run):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if match:
            candidates.append((int(match[1]), path))
    for step, path in sorted(candidates, reverse=True):
        try:
            validate_complete(path, world_size)
            return step, path
        except _CORRUPT as error:
            print(f"[Resume] Ignore incomplete/corrupt checkpoint {path}: {error}", flush=True)
    return None


def _resume(run, checkpoint, world_size):
    if not run.is_dir():
        raise FileNotFoundError(f"Resume run does not exist: {run}")
    latest = _latest_complete(run, world_size)
    if checkpoint == "latest":
        if latest is None:
            raise ValueError(f"No complete checkpoint in resume run: {run}")
        return str(latest[1]), str(run)
    match = re.fullmatch(r"model_(\d+)(?:\.pt)?", checkpoint or "")
    if not match:
        raise ValueError("checkpoint must be 'latest', model_N or model_N.pt")
    path = model_path(run / checkpoint)
    validate_resume_checkpoint(path, world_size)
    if latest is not None and int(match[1]) < latest[0]:
        raise ValueError("Cannot resume an older checkpoint into a run containing a newer complete checkpoint; "
                         "use weights initialization in a new run instead")
    return str(path), str(run)


def _new_run(root, run_name, now):
    current = now if now is not None else datetime.now(_BEIJING)
    if not isinstance(current, datetime):
        raise TypeError("now must be a datetime")
    if current.tzinfo is None:
        current = current.replace(tzinfo=_BEIJING)
    stamp = current.astimezone(_BEIJING).strftime("%Y-%m-%d_%H-%M-%S")
    base = stamp + ("_" + run_name if run_name else "")
    counter = 0
    while True:
        candidate = root / (base + (f"_{counter:02d}" if counter else ""))
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            counter += 1


def _publish(path, binding):
    temporary = None
    try:
        descriptor, filename = tempfile.mkstemp(prefix=path.name + ".tmp-", dir=path.parent)
        os.close(descriptor)
        temporary = Path(filename)
        write_json(temporary, binding)
        os.replace(temporary, path)
        temporary = None
        fsync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _bound_run(root, binding, launch_id, initial_checkpoint, resume_run, world_size):
    if not isinstance(binding, dict) or binding.get("format") != _FORMAT or binding.get("launch_id") != launch_id:
        raise ValueError("Invalid experiment launch binding")
    if not {"run", "resumed", "initial_checkpoint"} <= binding.keys() or not isinstance(binding["resumed"], bool):
        raise ValueError("Incomplete experiment launch binding")
    previous = binding["initial_checkpoint"]
    if previous is not None and (not isinstance(previous, dict) or not isinstance(previous.get("sha256"), str)
                                 or not re.fullmatch(r"[0-9a-f]{64}", previous["sha256"])):
        raise ValueError("Invalid initialization identity in launch binding")
    run = _run_path(root, binding.get("run"))
    if not run.is_dir():
        raise FileNotFoundError(f"Launch binding points to a missing run: {run}")
    if resume_run and resume_run != run.name:
        raise ValueError("This launch_id already belongs to a different resume run")
    latest = _latest_complete(run, world_size)
    if latest is not None:
        # A restart resumes the child independently of an expired/deleted parent
        # model or a changed dataset/config. No parent hashing is needed here.
        return str(latest[1]), str(run)
    if any(run.glob("model_*")) or binding.get("resumed"):
        raise ValueError(f"No complete checkpoint in bound run {run}; refusing to restart at iteration 0")
    current = inspect_initial_checkpoint(initial_checkpoint) if initial_checkpoint else None
    if (None if previous is None else previous["sha256"]) != (None if current is None else current["sha256"]):
        raise ValueError("Initialization parent differs from this launch binding; use a new launch_id")
    return None, str(run)


def resolve_experiment_run(log_root, run_name, world_size, *, initial_checkpoint=None,
                           resume_run=None, checkpoint="latest", auto_resume=True,
                           launch_id=None, now=None):
    """Return (checkpoint or None, actual run directory), creating only new runs.

    ``checkpoint`` selects an explicit resume point; otherwise it must remain
    ``latest``. Stable launch identities provide automatic restart continuity.
    Without one, a fresh call creates a fresh timestamped experiment. ``now``
    is an optional datetime for tests; naive datetimes are interpreted in Beijing.
    """
    run_name = _name(run_name, "run_name", empty=True)
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if not isinstance(auto_resume, bool):
        raise ValueError("auto_resume must be a boolean")
    if initial_checkpoint and resume_run:
        raise ValueError("initial_checkpoint and resume_run are mutually exclusive")
    if not resume_run and checkpoint != "latest":
        raise ValueError("checkpoint selects a resume run; use initial_checkpoint for weights initialization")
    if resume_run:
        _name(resume_run, "resume_run")
    root = Path(log_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    bound = bool(auto_resume and launch_id)
    if bound:
        launch_id = _launch_name(launch_id)
        registry = root / "_launches"
        registry.mkdir(exist_ok=True)
        binding_path = registry / (launch_id + ".json")
        with (registry / (launch_id + ".lock")).open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if binding_path.exists():
                binding = json.loads(binding_path.read_text())
                return _bound_run(root, binding, launch_id, initial_checkpoint, resume_run, world_size)
            result, binding = _create(root, run_name, world_size, initial_checkpoint, resume_run, checkpoint, now)
            binding.update(format=_FORMAT, launch_id=launch_id)
            _publish(binding_path, binding)
            return result
    result, _ = _create(root, run_name, world_size, initial_checkpoint, resume_run, checkpoint, now)
    return result


def _create(root, run_name, world_size, initial_checkpoint, resume_run, checkpoint, now):
    if resume_run:
        result = _resume(_run_path(root, resume_run), checkpoint, world_size)
        return result, {"run": resume_run, "resumed": True, "initial_checkpoint": None}
    parent = inspect_initial_checkpoint(initial_checkpoint) if initial_checkpoint else None
    run = _new_run(root, run_name, now)
    fsync_directory(root)
    return (None, str(run)), {"run": run.name, "resumed": False, "initial_checkpoint": parent}
