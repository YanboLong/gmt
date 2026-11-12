#!/usr/bin/env python3
"""Build a compatible GMT motion index on DSW, with bounded parallel header I/O."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
from itertools import islice
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", default="/opt/yanbo/gmt")
    parser.add_argument("--source", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    sys.path.insert(0, str(Path(args.code_root) / "source/whole_body_tracking"))
    from whole_body_tracking.utils.motion_catalog import (
        SCHEMA, catalogue_digest, load_catalogue, read_motion_metadata,
        validate_catalogue, write_catalogue,
    )
    from whole_body_tracking.utils.motion_data import resolve_motion_source

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(f"Index already exists; refusing to overwrite: {output}")
        started = time.monotonic()
        print(f"[{datetime.now(timezone.utc).isoformat()}] Discovering datasets: {args.source}", flush=True)
        files, infos = resolve_motion_source(args.source)
        if not files:
            raise ValueError("No motion files found")
        infos = infos or [("motions", None, files)]
        root = Path(args.data_root).resolve()
        catalogue = {"schema": SCHEMA, "root": str(root), "datasets": [], "motions": []}
        for name, weight, members in infos:
            catalogue["datasets"].append({"name": name, "weight": weight})
            print(f"Dataset {name}: {len(members)} files", flush=True)
        print(f"Discovered {len(files)} motions in {time.monotonic() - started:.1f}s; "
              f"reading headers with {args.workers} threads", flush=True)

        def read_entry(item):
            dataset, filename = item
            path = Path(filename).resolve()
            return {"path": path.relative_to(root).as_posix(), "dataset": dataset,
                    **read_motion_metadata(path)}

        items = ((dataset, filename) for dataset, (_, _, members) in enumerate(infos)
                 for filename in members)
        reading_started = last_report = time.monotonic()
        # A bounded batch avoids creating hundreds of thousands of pending futures.
        # map preserves YAML/dataset/file order, matching the serial GMT builder.
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            while batch := list(islice(items, 512)):
                catalogue["motions"].extend(executor.map(read_entry, batch))
                now = time.monotonic()
                done = len(catalogue["motions"])
                if now - last_report >= 5 or done == len(files):
                    rate = done / max(now - reading_started, 1e-6)
                    eta = (len(files) - done) / max(rate, 1e-6)
                    print(f"Headers {done}/{len(files)} ({100 * done / len(files):.1f}%) "
                          f"{rate:.1f} files/s; ETA {eta / 60:.1f} min", flush=True)
                    last_report = now

        validate_catalogue(catalogue)
        digest = catalogue_digest(catalogue)
        write_catalogue(catalogue, output)
        reloaded = load_catalogue(output)
        if catalogue_digest(reloaded) != digest or reloaded["root"] != str(root):
            raise RuntimeError("Published index failed round-trip validation")
        report = {
            "index": str(output), "schema": SCHEMA, "catalogue_sha256": digest,
            "motions": len(files), "datasets": [
                {"name": name, "motions": len(members)} for name, _, members in infos
            ], "frames": sum(m["frames"] for m in catalogue["motions"]),
            "fps_values": sorted({m["fps"] for m in catalogue["motions"]}),
            "size_bytes": output.stat().st_size,
            "elapsed_seconds": time.monotonic() - started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print("COMPLETE " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
