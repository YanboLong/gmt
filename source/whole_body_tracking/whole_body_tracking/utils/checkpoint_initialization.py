"""Start a new experiment from model weights, independently of training resume."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os

from .checkpoint_paths import is_bundle, manifest_path, model_path


@contextmanager
def _verified_parent(path):
    """Hash and deserialize one opened file, never reopen a replaceable pathname."""
    path = model_path(Path(path).expanduser()).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Initialization checkpoint does not exist: {path}")
    if any(part.startswith(("pending-", ".pending-")) for part in path.parts):
        raise ValueError("Cannot initialize from an unpublished pending checkpoint")
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        info = {"size": before.st_size, "sha256": digest.hexdigest()}
        marker = manifest_path(path)
        if is_bundle(path) or marker.exists():
            manifest = json.loads(marker.read_text())
            if manifest.get("model") != path.name or manifest.get("files", {}).get(path.name) != info:
                raise ValueError(f"Initialization model checksum differs from its manifest: {path}")
        stream.seek(0)
        yield stream, {"mode": "weights_only", "checkpoint": str(path), **info}
        after = os.fstat(stream.fileno())
        fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, field) != getattr(after, field) for field in fields):
            raise ValueError("Initialization checkpoint changed while verifying/loading")


def inspect_initial_checkpoint(path):
    """Verify the parent model only; sampling sidecars and GPU count are irrelevant."""
    with _verified_parent(path) as (_, evidence):
        return evidence


def initialize_weights(runner, path):
    """Load policy/value and their normalizers into a fresh runner, never old progress."""
    import torch

    if runner.current_learning_iteration != 0 or getattr(runner, "_initialization", None):
        raise ValueError("Weights initialization requires a new runner at iteration 0")
    for name in ("actor_optimizer", "critic_optimizer"):
        if getattr(runner.alg, name).state:
            raise ValueError("Weights initialization requires fresh optimizers")

    # Hold the same descriptor across fingerprint validation and torch.load.
    # The context checks mutations before any live model state is changed.
    with _verified_parent(path) as (stream, evidence):
        loaded = torch.load(stream, map_location=runner.device, weights_only=False)
    source = Path(evidence["checkpoint"])
    modules = [("model_state_dict", runner.alg.policy)]
    if runner.empirical_normalization:
        modules.extend((("obs_norm_state_dict", runner.obs_normalizer),
                        ("privileged_obs_norm_state_dict", runner.privileged_obs_normalizer)))

    # Validate every module before mutating any weights; a shape mismatch must
    # not leave a partially initialized model behind.
    for key, module in modules:
        state = loaded.get(key)
        expected = module.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError(f"Initialization {key} keys differ from the current model")
        for name, value in state.items():
            if not isinstance(value, torch.Tensor) or value.shape != expected[name].shape:
                raise ValueError(f"Initialization tensor shape differs: {key}.{name}")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Initialization tensor is nonfinite: {key}.{name}")
    for key, module in modules:
        module.load_state_dict(loaded[key], strict=True)

    evidence.update(source_saved_iteration=loaded.get("iter"), initial_iteration=0,
                    restored=[key for key, _ in modules], fresh_optimizer=True,
                    fresh_sampling=True, learning_rate=runner.alg.learning_rate,
                    critic_learning_rate=runner.alg.critic_learning_rate)
    runner._initialization = evidence
    runner._last_saved_iteration = -1
    runner._checkpoint_pending = False
    if not runner.disable_logs:
        print(f"[Initialize] weights={source}; source_saved_iteration={loaded.get('iter')}; "
              "new iteration=0; fresh optimizers/sampling; normalizers retained", flush=True)
    return evidence


def write_initialization_receipt(log_dir, evidence):
    """Publish optional provenance atomically so disk-full cannot leave partial JSON."""
    from .checkpoint_transaction import write_json
    target = Path(log_dir) / "initialization.json"
    temporary = target.with_suffix(".json.tmp")
    try:
        write_json(temporary, evidence)
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
