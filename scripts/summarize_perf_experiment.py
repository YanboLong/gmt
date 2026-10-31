"""Summarize bounded training trials; excludes checkpoint symlinks and warmup."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(root: Path, warmup: int = 10):
    result = {}
    for run in sorted(root.iterdir()):
        if not run.is_dir() or run.is_symlink():
            continue
        timing = run / "iteration_timings.csv"
        completion = run / "training_completion.json"
        if not timing.exists() or not completion.exists():
            continue
        with timing.open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) <= warmup:
            continue
        steady = rows[warmup:]
        stats = {}
        for key in ("collection_s", "learning_s", "compute_s", "wall_s"):
            values = np.array([float(row[key]) for row in steady])
            assert np.isfinite(values).all()
            stats[key] = dict(mean=float(values.mean()), median=float(np.median(values)),
                              std=float(values.std(ddof=1)), p95=float(np.percentile(values, 95)))
        anomalies = []
        for path in sorted(run.glob("anomaly_log_rank*.txt")):
            anomalies.extend(line for line in path.read_text().splitlines()
                             if "ANOMALY" in line or "GRAD-NaN-LOCAL" in line)
        discarded = run / "discarded_rollouts.log"
        metrics = {}
        if list(run.glob("events.out.tfevents.*")):
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            events = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
            for key in events.Tags()["scalars"]:
                if key in ("Train/mean_reward", "Train/mean_episode_length", "Loss/value_function", "Loss/surrogate") or "mpjpe" in key:
                    samples = [v.value for v in events.Scalars(key) if v.step >= int(steady[0]["iteration"])]
                    if samples:
                        metrics[key] = dict(mean=float(np.mean(samples)), last=float(samples[-1]))
        result[run.name] = dict(iterations=len(rows), measured_iterations=len(steady),
                                first_iteration=int(steady[0]["iteration"]), last_iteration=int(steady[-1]["iteration"]),
                                timings=stats, anomaly_count=len(anomalies),
                                discarded_rollouts=len(discarded.read_text().splitlines()) if discarded.exists() else 0,
                                metrics=metrics, completion=json.loads(completion.read_text()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.warmup)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, row in result.items():
        print(name, row["measured_iterations"], {key: round(value["mean"], 4) for key, value in row["timings"].items()},
              "anomalies", row["anomaly_count"], "discarded", row["discarded_rollouts"])
