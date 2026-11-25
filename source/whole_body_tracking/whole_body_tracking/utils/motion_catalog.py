"""Small, portable NPZ catalogue; only the resident pool reads full arrays.

Like S0's motion metadata, this separates discovery from loading. JSON avoids
pickle execution and paths are relative to a relocatable data root. NPZ array
headers provide frame counts without decompressing the full reference state.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .motion_config import config_relative_path, read_data_config, select_catalogue
from .motion_data import resolve_motion_source

SCHEMA = "gmt-motion-index-v1"


def read_motion_metadata(path):
    """Read a numeric NPZ container (also accepts legacy .npy-named ZIPs)."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("joint_pos.npy") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"Unsupported NPY header {version}: {path}")
        if len(shape) != 2 or shape[0] < 1 or shape[1] < 1 or dtype.hasobject:
            raise ValueError(f"Invalid joint_pos header: {path}")
        with archive.open("fps.npy") as stream:
            fps = float(np.asarray(np.lib.format.read_array(stream, allow_pickle=False)).item())
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid FPS: {path}")
    return {"frames": int(shape[0]), "fps": fps, "size_bytes": Path(path).stat().st_size}


def catalogue_digest(catalogue):
    # Mount locations may differ; relative file identities and metadata may not.
    payload = {key: catalogue[key] for key in ("schema", "datasets", "motions")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_catalogue(source, *, data_root=None):
    files, infos = resolve_motion_source(source)
    if not files:
        raise ValueError(f"No motions in {source}")
    paths = [Path(file).resolve() for file in files]
    root = Path(data_root).resolve() if data_root else Path(os.path.commonpath([str(p.parent) for p in paths]))
    infos = infos or [("motions", None, files)]
    catalogue = {"schema": SCHEMA, "root": str(root), "datasets": [], "motions": []}
    seen = set()
    for dataset, (name, weight, members) in enumerate(infos):
        if weight is not None and (not math.isfinite(weight) or weight <= 0):
            raise ValueError(f"Invalid dataset weight: {name}")
        catalogue["datasets"].append({"name": name, "weight": weight})
        for file in members:
            path = Path(file).resolve()
            relative = path.relative_to(root).as_posix()
            if relative in seen:
                raise ValueError(f"Duplicate motion: {path}")
            seen.add(relative)
            catalogue["motions"].append({"path": relative, "dataset": dataset, **read_motion_metadata(path)})
    validate_catalogue(catalogue)
    return catalogue


def validate_catalogue(catalogue):
    if catalogue.get("schema") != SCHEMA:
        raise ValueError("Unsupported motion index schema")
    datasets, motions = catalogue["datasets"], catalogue["motions"]
    if not datasets or not motions:
        raise ValueError("Motion index must contain datasets and motions")
    weights = [dataset["weight"] for dataset in datasets]
    if any(w is None for w in weights) and any(w is not None for w in weights):
        raise ValueError("Dataset weights must be all explicit or all omitted")
    if any(w is not None and (not math.isfinite(w) or w <= 0) for w in weights):
        raise ValueError("Invalid dataset weight")
    seen = set()
    for motion in motions:
        path = Path(motion["path"])
        if path.is_absolute() or ".." in path.parts or str(path) in seen:
            raise ValueError(f"Invalid or duplicate relative motion path: {path}")
        seen.add(str(path))
        if not 0 <= motion["dataset"] < len(datasets):
            raise ValueError("Invalid dataset index")
        if motion["frames"] < 1 or not math.isfinite(motion["fps"]) or motion["fps"] <= 0:
            raise ValueError(f"Invalid frame count/FPS: {path}")
    if {m["dataset"] for m in motions} != set(range(len(datasets))):
        raise ValueError("Empty datasets in motion index")


def write_catalogue(catalogue, output):
    """Publish atomically so readers never see a partially written index."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(catalogue, root=os.path.relpath(catalogue["root"], output.parent))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            json.dump(payload, stream, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, output)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def load_catalogue(source, *, data_root=None):
    path = Path(source).resolve()
    config = read_data_config(path)
    if config is not None:
        root = data_root
        if root is None and "root" in config:
            root = config_relative_path(path, config["root"])
        catalogue = load_catalogue(config_relative_path(path, config["index"]), data_root=root)
        catalogue = select_catalogue(catalogue, config)
        validate_catalogue(catalogue)
        return catalogue
    if path.suffix.lower() != ".json":
        return build_catalogue(path, data_root=data_root)
    catalogue = json.loads(path.read_text())
    validate_catalogue(catalogue)
    root = Path(data_root).resolve() if data_root else (path.parent / catalogue["root"]).resolve()
    catalogue["root"] = str(root)
    return catalogue


def pool_sources(catalogue, indices, *, dataset_weights=None):
    """Preserve full-catalogue priors, optionally supplied by runtime YAML."""
    if dataset_weights is not None and (
        len(dataset_weights) != len(catalogue["datasets"])
        or any(isinstance(w, bool) or not math.isfinite(w) or w <= 0 for w in dataset_weights)
    ):
        raise ValueError("dataset_weights must supply one finite positive weight per dataset")
    totals = [0] * len(catalogue["datasets"])
    for motion in catalogue["motions"]:
        totals[motion["dataset"]] += motion["frames"]
    infos = []
    for dataset, info in enumerate(catalogue["datasets"]):
        members = [str(Path(catalogue["root"]) / catalogue["motions"][i]["path"])
                   for i in indices if catalogue["motions"][i]["dataset"] == dataset]
        if members:
            weight = (dataset_weights[dataset] if dataset_weights is not None else
                      info["weight"] if info["weight"] is not None else float(totals[dataset]))
            infos.append((info["name"], weight, members))
    return [file for _, _, files in infos for file in files], infos
