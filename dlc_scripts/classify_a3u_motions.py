#!/usr/bin/env python3
"""Build reusable whole-motion category fractions without changing any NPZ.

An existing manifest is a metadata-validated cache. The audited November 17
``clips.jsonl`` report can also be reused with --cache-index/--cache-geometry;
only new or changed motions (for example v4) are read again.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
# Offline classification must not import Gym registrations or initialize CUDA.
# Load the small utilities under a private namespace package; their relative
# imports remain valid without executing whole_body_tracking/__init__.py.
_UTILS_PACKAGE = "_gmt_offline_classification_utils"
if _UTILS_PACKAGE not in sys.modules:
    package = types.ModuleType(_UTILS_PACKAGE)
    package.__path__ = [str(ROOT / "source/whole_body_tracking/whole_body_tracking/utils")]
    sys.modules[_UTILS_PACKAGE] = package
_catalogue = importlib.import_module(f"{_UTILS_PACKAGE}.motion_catalog")
_classification = importlib.import_module(f"{_UTILS_PACKAGE}.motion_classification")
catalogue_digest, load_catalogue = _catalogue.catalogue_digest, _catalogue.load_catalogue
LABELS, RULES, classify_motion = _classification.LABELS, _classification.RULES, _classification.classify_motion

SCHEMA = "gmt-motion-categories-v1"
_DATA_ROOT = None
_GEOMETRY = None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def init_worker(data_root, geometry):
    global _DATA_ROOT, _GEOMETRY
    _DATA_ROOT, _GEOMETRY = Path(data_root), geometry


def work(motion):
    filename = _DATA_ROOT / motion["path"]
    row = {key: motion[key] for key in ("path", "frames", "fps", "size_bytes")}
    try:
        before = filename.stat()
        if before.st_size != motion["size_bytes"]:
            raise ValueError("File size differs from catalogue")
        classified = classify_motion(filename, motion, _GEOMETRY)
        after = filename.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("File changed during classification")
        return {**row, **classified, "status": "ok"}
    except Exception as exc:
        return {**row, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def valid_counts(row, motion):
    counts = row.get("frames_by_class")
    return (row.get("status", "ok") == "ok" and row.get("frames") == motion["frames"]
            and math.isclose(float(row.get("fps", 0)), motion["fps"], abs_tol=1e-6)
            and row.get("size_bytes") == motion["size_bytes"]
            and isinstance(counts, dict) and set(counts) == set(LABELS)
            and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in counts.values())
            and sum(counts.values()) == motion["frames"])


def read_caches(paths, expected, geometry_sha, legacy_index=None, legacy_geometry=None):
    legacy = None
    if legacy_index:
        legacy = {motion["path"]: motion for motion in load_catalogue(legacy_index)["motions"]}
    reusable = {}
    rules_sha = digest(RULES)
    for cache_path in paths:
        cache_path = Path(cache_path)
        with cache_path.open() as stream:
            first = stream.readline()
            if not first:
                continue
            header = json.loads(first)
            modern = header.get("type") == "metadata" and header.get("schema") == SCHEMA
            if modern:
                if header.get("rules_sha256") != rules_sha or header.get("geometry_sha256") != geometry_sha:
                    raise ValueError(f"Cache rules/geometry differ: {cache_path}")
            else:
                summary_path = cache_path.parent / "summary.json"
                if not legacy or not legacy_geometry or not summary_path.is_file():
                    raise ValueError("Legacy caches require --cache-index, --cache-geometry and their original summary.json")
                summary = json.loads(summary_path.read_text())
                if summary.get("rules") != RULES or digest(json.loads(Path(legacy_geometry).read_text())) != geometry_sha:
                    raise ValueError(f"Legacy cache rules/geometry differ: {cache_path}")
                stream.seek(0)
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                motion = expected.get(row.get("path"))
                if motion is None:
                    continue
                if not modern and "size_bytes" not in row:
                    old = legacy.get(row["path"], {})
                    row["size_bytes"] = old.get("size_bytes")
                if valid_counts(row, motion):
                    reusable[motion["path"]] = {key: row[key] for key in
                                               ("path", "frames", "fps", "size_bytes", "frames_by_class")}
    return reusable


def build(args):
    catalogue = load_catalogue(args.index, data_root=args.data_root)
    motions = catalogue["motions"]
    expected = {motion["path"]: motion for motion in motions}
    geometry = json.loads(Path(args.geometry).read_text())
    geometry_sha = digest(geometry)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a published manifest: {output}")
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise FileExistsError(f"Partial manifest exists: {temporary}; reuse it with --cache and choose a new output")
    started = time.monotonic()
    print(f"Reading validated caches for {len(motions)} motions", flush=True)
    reusable = read_caches(args.cache, expected, geometry_sha, args.cache_index, args.cache_geometry)
    pending = [motion for motion in motions if motion["path"] not in reusable]
    metadata = {"type": "metadata", "schema": SCHEMA, "catalogue_sha256": catalogue_digest(catalogue),
                "rules_sha256": digest(RULES), "geometry_sha256": geometry_sha,
                "semantics": "whole_clip_class_frame_fractions_not_start_frame_constraints",
                "created_utc": datetime.now(timezone.utc).isoformat()}
    summary = {**metadata, "index": str(Path(args.index).resolve()), "output": str(output),
               "total_files": len(motions), "reused_files": len(reusable), "computed_files": 0,
               "errors": 0, "completed": 0, "datasets": {}, "rules": RULES, "labels": LABELS}
    dataset_lookup = {motion["path"]: catalogue["datasets"][motion["dataset"]]["name"] for motion in motions}

    def record(stream, row):
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        summary["completed"] += 1
        if row.get("status", "ok") != "ok":
            summary["errors"] += 1
            return
        name = dataset_lookup[row["path"]]
        bucket = summary["datasets"].setdefault(name, {"files": 0, "frames": 0, "hours": 0.,
                                                       "frames_by_class": dict.fromkeys(LABELS, 0)})
        bucket["files"] += 1
        bucket["frames"] += row["frames"]
        bucket["hours"] += row["frames"] / row["fps"] / 3600
        for key, count in row["frames_by_class"].items():
            bucket["frames_by_class"][key] += count

    def report():
        summary["elapsed_seconds"] = time.monotonic() - started
        target = output.with_suffix(".summary.json")
        staging = target.with_suffix(".tmp")
        staging.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        os.replace(staging, target)
        print(json.dumps({key: summary[key] for key in
                          ("completed", "total_files", "reused_files", "computed_files", "errors", "elapsed_seconds")}), flush=True)

    print(f"Reusing {len(reusable)}; classifying {len(pending)} with {args.workers} workers", flush=True)
    with temporary.open("x") as stream:
        stream.write(json.dumps(metadata, sort_keys=True) + "\n")
        for motion in motions:
            cached = reusable.get(motion["path"])
            if cached:
                record(stream, {**cached, "status": "ok"})
        reusable.clear()
        stream.flush()
        report()
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                     initargs=(catalogue["root"], geometry)) as pool:
                last = time.monotonic()
                for start in range(0, len(pending), 1024):
                    for row in pool.map(work, pending[start:start + 1024], chunksize=8):
                        record(stream, row)
                        summary["computed_files"] += 1
                    stream.flush()
                    if time.monotonic() - last >= 10:
                        report()
                        last = time.monotonic()
        os.fsync(stream.fileno())
    summary["state"] = "failed" if summary["errors"] else "complete"
    if summary["errors"]:
        report()
        raise RuntimeError(f"{summary['errors']} classification failures; inspect {temporary}, no final manifest published")
    # Independently check every row's identity, counts and uniqueness before publication.
    seen = set()
    with temporary.open() as stream:
        next(stream)
        for line in stream:
            row = json.loads(line)
            if row["path"] in seen or not valid_counts(row, expected[row["path"]]):
                raise RuntimeError(f"Invalid or duplicate published classification: {row['path']}")
            seen.add(row["path"])
    if seen != expected.keys():
        raise RuntimeError("Published manifest does not cover the selected catalogue")
    os.replace(temporary, output)
    sha = hashlib.sha256()
    with output.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    summary["manifest_sha256"] = sha.hexdigest()
    report()
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--data-root", help="Override relocatable catalogue root")
    parser.add_argument("--output", required=True, help="New JSONL manifest; existing files are never overwritten")
    parser.add_argument("--geometry", default=str(ROOT / "config/a3u/sampling/a3u_foot_geometry.json"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cache", action="append", default=[], help="Previous formal manifest or audited clips.jsonl")
    parser.add_argument("--cache-index", help="Original index used by a legacy clips.jsonl cache")
    parser.add_argument("--cache-geometry", help="Original foot geometry used by a legacy clips.jsonl cache")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(args)


if __name__ == "__main__":
    main()
