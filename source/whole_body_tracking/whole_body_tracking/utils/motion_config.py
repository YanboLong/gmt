"""One training YAML: shared metadata index, selected paths and sampling shares."""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath

import yaml


SAMPLING_KEYS = {"directory_weights", "category_weights", "category_manifest"}


def read_data_config(source):
    """Return a validated indexed YAML, or None for a legacy motion source.

    Accept either the data-only mapping or an experiment YAML's ``data``
    mapping. Training parameters outside ``data`` never affect selection or
    sampling identities. Index/root/manifest paths remain relative to the
    original YAML; dataset paths are relative to the index's data root.
    """
    path = Path(source)
    if path.is_dir():
        path = path / "config.yaml"
        if not path.is_file():
            return None
    if path.suffix.lower() not in {".yaml", ".yml"}:
        return None
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(config, dict) and "data" in config:
        if "index" in config:
            raise ValueError("Put the motion index inside data, not at both YAML levels")
        config = config["data"]
        if not isinstance(config, dict) or "index" not in config:
            raise ValueError("Training data must be a mapping with index and datasets")
    if not isinstance(config, dict) or "index" not in config:
        return None
    if set(config) - {"index", "root", "datasets"} - SAMPLING_KEYS:
        raise ValueError("Indexed data config accepts index, root, datasets, "
                         "directory_weights, category_weights and category_manifest")
    index = config["index"]
    if not isinstance(index, str) or not index or Path(index).suffix.lower() != ".json":
        raise ValueError("index must point to a shared .json motion index")
    if "root" in config and (not isinstance(config["root"], str) or not config["root"]):
        raise ValueError("root must be a nonempty data directory path")
    entries = config.get("datasets")
    if not isinstance(entries, list) or not entries:
        raise ValueError("datasets must list at least one selected {path, optional weight}")
    normalized, seen = [], set()
    for item in entries:
        if not isinstance(item, dict) or set(item) - {"path", "weight"}:
            raise ValueError("Each selected dataset accepts path and optional weight only")
        name = item.get("path")
        if not isinstance(name, str) or not name:
            raise ValueError("Each selected dataset needs a relative path")
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or str(relative) in {"", "."}:
            raise ValueError(f"Dataset path must be a nonempty relative directory: {name!r}")
        name = relative.as_posix()
        if name in seen:
            raise ValueError(f"Duplicate selected dataset path: {name}")
        seen.add(name)
        weight = item.get("weight")
        if "weight" in item:
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                raise ValueError("Dataset weight must be finite and positive; omit a path to exclude it")
            weight = float(weight)
        normalized.append({"path": name, "weight": weight})
    if any(item["weight"] is None for item in normalized) and any(item["weight"] is not None for item in normalized):
        raise ValueError("Specify weight for every selected dataset, or omit all weights")
    return dict(config, datasets=normalized)


def config_relative_path(source, value):
    source = Path(source).resolve()
    if source.is_dir():
        source = source / "config.yaml"
    return (source.parent / value).resolve()


def select_catalogue(catalogue, config):
    """Filter/group index metadata only; most-specific path wins on overlap."""
    entries = config["datasets"]
    buckets = [[] for _ in entries]
    ordered = sorted(range(len(entries)), key=lambda i: -len(PurePosixPath(entries[i]["path"]).parts))
    for motion in catalogue["motions"]:
        for dataset in ordered:
            if motion["path"].startswith(entries[dataset]["path"] + "/"):
                buckets[dataset].append(dict(motion, dataset=dataset))
                break
    empty = [entry["path"] for entry, bucket in zip(entries, buckets) if not bucket]
    if empty:
        raise ValueError(f"Selected paths have no indexed motions after grouping: {empty}")
    selected = {
        "schema": catalogue["schema"], "root": catalogue["root"],
        "datasets": [{"name": entry["path"], "weight": entry["weight"]} for entry in entries],
        "motions": [motion for bucket in buckets for motion in bucket],
    }
    if 'training_identity' in catalogue:
        from .motion_catalog_identity import catalogue_digest, raw_digest
        catalogue_digest(catalogue)  # Reject a stale identity before selection.
        identity = catalogue['training_identity']
        content = raw_digest(selected, storage_independent=True)
        if content == identity['content_digest']:
            selected['training_identity'] = dict(identity)
        elif content in identity.get('selections', {}):
            selected['training_identity'] = {
                'schema': identity['schema'], 'content_digest': content,
                'original_digest': identity['selections'][content],
            }
    return selected


def register_selection_identity(catalogue, config, previous):
    """Consolidate a verified legacy weighted index without retaining its rows.

    This is an offline migration step, never a training-time second-index read.
    Require identical current metadata, motion order and dataset weights; only
    then carry the previous index's validated checkpoint identity into the
    shared index as a pair of hashes. Other selections cannot use this identity.
    """
    from .motion_catalog_identity import catalogue_digest, preserve_training_identity, raw_digest

    selected = select_catalogue(catalogue, config)
    if raw_digest(selected) != raw_digest(previous):
        raise ValueError('Legacy index and YAML selection differ in motions, order, sizes or weights')
    original = catalogue_digest(previous)
    catalogue_digest(catalogue)
    if 'training_identity' not in catalogue:
        preserve_training_identity(catalogue, catalogue)
    content = raw_digest(selected, storage_independent=True)
    identity = catalogue['training_identity']
    existing = (identity['original_digest'] if content == identity['content_digest']
                else identity.get('selections', {}).get(content))
    if existing is not None and existing != original:
        raise ValueError('Conflicting legacy identity for the same YAML selection')
    if content != identity['content_digest']:
        identity.setdefault('selections', {})[content] = original
