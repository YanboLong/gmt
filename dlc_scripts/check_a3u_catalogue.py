#!/usr/bin/env python3
"""Read-only S0-threshold autocheck of the exact GMT motion catalogue.

The checker source directory contains the soma_retargeter package. Reports and
code snapshots belong outside the dataset. No training files are rewritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

CHECKS = {
    "floating": "is_floating", "joint_discontinuity": "has_discontinuity",
    "self_collision": "has_self_collision", "jitter": "has_jitter",
    "ground_penetration": "has_penetration",
}
_ROOT = None
_OPTIONS = None
_CHECKER = None


def initialize(checker_source, root, options):
    global _ROOT, _OPTIONS, _CHECKER
    sys.path.insert(0, str(checker_source))
    from soma_retargeter.postprocess import auto_check_npz
    auto_check_npz._init_worker(options)
    _ROOT, _OPTIONS, _CHECKER = Path(root), options, auto_check_npz


def inspect_motion(row):
    path = _ROOT / row["path"]
    started = time.monotonic()
    try:
        before = path.stat()
        result = _CHECKER._work(path)
        after = path.stat()
        unchanged = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        result["source_unchanged_during_check"] = unchanged
        if not unchanged:
            raise RuntimeError("Source changed during inspection")
        if result["status"] != "error":
            if result["num_frames"] != row["frames"] or abs(result["fps"]-row["fps"]) > 1e-6:
                raise RuntimeError("Frames/fps differ from training index")
        result["source_size_bytes"] = before.st_size
        result["source_mtime_ns"] = before.st_mtime_ns
        result["index_size_matches"] = before.st_size == row.get("size_bytes", before.st_size)
    except Exception as exc:
        result = {"status": "error", "is_abnormal": None, "error": f"{type(exc).__name__}: {exc}"}
    result.update(relative_path=row["path"], dataset=row["dataset"],
                  catalogue_frames=row["frames"], elapsed_seconds=time.monotonic()-started)
    return result


def counter():
    return dict(total=0, completed=0, checked=0, normal=0, abnormal=0, error=0,
                total_frames=0, completed_frames=0, checked_frames=0,
                **{k: 0 for k in CHECKS})


def update(counts, result):
    counts["completed"] += 1
    counts["completed_frames"] += result["catalogue_frames"]
    counts[result["status"]] += 1
    if result["status"] != "error":
        counts["checked"] += 1
        counts["checked_frames"] += result["num_frames"]
        for name, flag in CHECKS.items():
            counts[name] += int(result[name][flag])


def ratios(counts):
    return {**counts, "percent_of_all": {k: round(100*counts[k]/counts["total"], 6) if counts["total"] else 0
                                        for k in ["normal", "abnormal", "error", *CHECKS]},
            "percent_of_checked": {k: round(100*counts[k]/counts["checked"], 6) if counts["checked"] else None
                                   for k in ["normal", "abnormal", *CHECKS]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--checker-source", required=True, type=Path)
    parser.add_argument("--robot-xml", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--limit", type=int, help="Evenly spaced preflight sample; omitted for full inspection")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers/limit must be positive")
    index_path = args.index.resolve(strict=True)
    index_bytes = index_path.read_bytes()
    index = json.loads(index_bytes)
    if index["schema"] != "gmt-motion-index-v1":
        raise ValueError("Not a GMT motion index")
    root = (index_path.parent / index.get("root", ".")).resolve(strict=True)
    rows = index["motions"]
    paths = [row["path"] for row in rows]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate paths in index")
    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths):
        raise ValueError("Catalogue path escapes dataset root")
    inventory = set()
    for dataset in index["datasets"]:
        for base, dirs, files in os.walk(root / dataset["name"]):
            for name in files:
                if name.endswith(".npz"):
                    inventory.add((Path(base)/name).relative_to(root).as_posix())
    inventory_check = dict(indexed=len(paths), found=len(inventory),
                           unindexed=sorted(inventory-set(paths)), missing=sorted(set(paths)-inventory))
    if inventory_check["missing"] or inventory_check["unindexed"]:
        raise ValueError(f"Inventory differs from training index: "
                         f"{len(inventory_check['missing'])} missing, {len(inventory_check['unindexed'])} unindexed")
    if args.limit and args.limit < len(rows):
        positions = [i*(len(rows)-1)//max(args.limit-1, 1) for i in range(args.limit)]
        rows = [rows[i] for i in positions]
    options = dict(robot_xml=str(args.robot_xml.resolve(strict=True)), root_body="pelvis_link",
                   foot_bodies=["left_ankle_roll_Link", "right_ankle_roll_Link"], ground_z=0.,
                   checks=dict(layout="named", quat_order=None, skip_floating_check=False,
                               height_threshold=.06, min_seconds=1.5, min_ratio=.25))
    checker_source = args.checker_source.resolve(strict=True)
    initialize(checker_source, root, options)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/"inventory.json").write_text(json.dumps(inventory_check, indent=2)+"\n")
    (args.output_dir/"catalogue.json").write_bytes(index_bytes)
    overall = counter()
    groups = {d["name"]: counter() for d in index["datasets"]}
    for row in rows:
        for c in [overall, groups[index["datasets"][row["dataset"]]["name"]]]:
            c["total"] += 1
            c["total_frames"] += row["frames"]
    metadata = dict(schema="gmt-a3u-catalogue-qc-v1", state="running", sample_only=bool(args.limit),
                    started_at=datetime.now(timezone.utc).isoformat(), index=str(index_path),
                    catalogue_sha256=hashlib.sha256(index_bytes).hexdigest(), options=options,
                    workers=args.workers, inventory_matched=True,
                    compiled_model_sha256=_CHECKER._model_hash(_CHECKER._REPLAY.model),
                    source_sha256={str(p.relative_to(checker_source)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(checker_source.rglob("*.py"))},
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    units="motion files; classes overlap", errors_are_not_normal=True)
    overlap = Counter()
    errors = Counter()
    first_errors = []
    began = time.monotonic()

    def snapshot(state):
        elapsed = time.monotonic()-began
        result = {**metadata, "state": state, "updated_at": datetime.now(timezone.utc).isoformat(),
                  "elapsed_seconds": elapsed, "overall": ratios(overall),
                  "datasets": {k: ratios(v) for k, v in groups.items()},
                  "overlap_combinations": dict(overlap), "error_counts": dict(errors), "first_errors": first_errors,
                  "completed_frames_per_second": overall["completed_frames"]/elapsed if elapsed else 0}
        _CHECKER._atomic_json(args.output_dir/"summary.json", result)
        return result

    snapshot("running")
    pool = None
    try:
        if args.workers > 1:
            pool = mp.get_context("spawn").Pool(args.workers, initializer=initialize,
                    initargs=(checker_source, root, options))
            results = pool.imap_unordered(inspect_motion, rows, chunksize=4)
        else:
            results = map(inspect_motion, rows)
        last = began
        with (args.output_dir/"reports.jsonl").open("x", buffering=1024*1024) as stream:
            for result in results:
                name = index["datasets"][result["dataset"]]["name"]
                result["dataset_name"] = name
                update(overall, result)
                update(groups[name], result)
                if result["status"] == "error":
                    errors[result["error"]] += 1
                    if len(first_errors) < 20:
                        first_errors.append({"path": result["relative_path"], "error": result["error"]})
                elif result["status"] == "abnormal":
                    overlap["+".join(k for k, flag in CHECKS.items() if result[k][flag])] += 1
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+"\n")
                now = time.monotonic()
                if now-last >= 10 or overall["completed"] == overall["total"]:
                    stream.flush()
                    current = snapshot("running")
                    print(json.dumps({"completed":overall["completed"], "total":overall["total"],
                                      "abnormal":overall["abnormal"], "error":overall["error"],
                                      "frames_per_second":round(current["completed_frames_per_second"], 1),
                                      "elapsed_seconds":round(current["elapsed_seconds"], 1)}), flush=True)
                    last = now
        if pool:
            pool.close()
            pool.join()
            pool = None
        if hashlib.sha256(index_path.read_bytes()).hexdigest() != metadata["catalogue_sha256"]:
            raise RuntimeError("Training index changed during inspection")
        snapshot("complete")
    except BaseException:
        if pool:
            pool.terminate()
            pool.join()
        snapshot("interrupted")
        raise
    return 2 if overall["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
