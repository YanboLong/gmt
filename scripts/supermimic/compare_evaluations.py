"""Compare complete fixed-protocol evaluations motion by motion without running simulation."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from experiment import read_report, write_json


def compare(before, after, output):
    old_report, new_report = read_report(before), read_report(after)
    old_summary, new_summary = old_report["summary"], new_report["summary"]
    if any(old_summary[k] != new_summary[k] for k in ("seed", "protocol", "motions")):
        raise ValueError("Evaluation protocols differ")
    inventory = [(r["motion_file"], r["frames"]) for r in old_report["motions"]]
    if inventory != [(r["motion_file"], r["frames"]) for r in new_report["motions"]]:
        raise ValueError("Evaluation motion inventories differ")
    if len({path for path, _ in inventory}) != len(inventory):
        raise ValueError("Duplicate motions in evaluation")
    for report in (old_report, new_report):
        if any(
            type(r["completed"]) is not bool or type(r["failed"]) is not bool or r["completed"] == r["failed"]
            for r in report["motions"]
        ):
            raise ValueError("Each motion must be either completed or failed")
    rows = [
        dict(
            motion_file=old["motion_file"],
            frames=old["frames"],
            old_return=old["normalized_return"],
            new_return=new["normalized_return"],
            return_delta=new["normalized_return"] - old["normalized_return"],
            old_failed=old["failed"],
            new_failed=new["failed"],
            old_failure_frame=old["failure_frame"],
            new_failure_frame=new["failure_frame"],
        )
        for old, new in zip(old_report["motions"], new_report["motions"], strict=True)
    ]
    deltas = [row["return_delta"] for row in rows]
    report = dict(
        before=old_summary,
        after=new_summary,
        motion_inventory_identical=True,
        improved=sum(delta > 0 for delta in deltas),
        regressed=sum(delta < 0 for delta in deltas),
        unchanged=sum(delta == 0 for delta in deltas),
        mean_return_delta=statistics.mean(deltas),
        median_return_delta=statistics.median(deltas),
        recovered=[r for r in rows if r["old_failed"] and not r["new_failed"]],
        new_failures=[r for r in rows if not r["old_failed"] and r["new_failed"]],
        persistent_failures=[r for r in rows if r["old_failed"] and r["new_failed"]],
        largest_regressions=sorted(rows, key=lambda r: r["return_delta"])[:15],
        largest_improvements=sorted(rows, key=lambda r: r["return_delta"], reverse=True)[:15],
    )
    if output.suffix:
        raise ValueError("Use an output base path without an extension")
    json_path, csv_path = output.with_suffix(".json"), output.with_suffix(".csv")
    if json_path.exists() or csv_path.exists():
        raise ValueError("Use new output paths; existing comparisons are not overwritten")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    with temporary_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary_csv.replace(csv_path)
    write_json(json_path, report)
    compact = {
        k: len(v) if isinstance(v, list) else v
        for k, v in report.items()
        if k not in ("largest_regressions", "largest_improvements")
    }
    print(json.dumps(compact, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Output base path, without .json or .csv")
    args = parser.parse_args()
    compare(args.before.resolve(), args.after.resolve(), args.output.resolve())
