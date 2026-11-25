"""One training YAML: shared metadata index, selected paths and sampling shares."""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath

import yaml


SAMPLING_KEYS = {"directory_weights", "category_weights", "category_manifest"}


def read_data_config(source):
    """Return a validated indexed YAML, or None for a legacy motion source.

    Index/root/manifest paths are relative to the YAML. Dataset paths are
    relative to the index's data root, and never require a filesystem scan.
    """
    path = Path(source)
    if path.is_dir():
        path = path / "config.yaml"
        if not path.is_file():
            return None
    if path.suffix.lower() not in {".yaml", ".yml"}:
        return None
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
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
    return {
        "schema": catalogue["schema"], "root": catalogue["root"],
        "datasets": [{"name": entry["path"], "weight": entry["weight"]} for entry in entries],
        "motions": [motion for bucket in buckets for motion in bucket],
    }
