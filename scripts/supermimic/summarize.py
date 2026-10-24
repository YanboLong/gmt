"""Summarize recorded training stages and plot reward/error/timing without touching the job."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize(directories, output):
    rows = []
    for directory in directories:
        with (directory / "metrics.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row.get("iteration") and row.get("wall_s"):
                    rows.append(dict(row, run=str(directory)))
    if not rows:
        raise ValueError("No complete recorded iterations")
    # Resume can replay a few iterations after the last checkpoint: retain the
    # latest recorded optimization result for each iteration in plotted curves.
    latest = {int(row["iteration"]): row for row in rows}
    ordered = [latest[k] for k in sorted(latest)]

    def stats(selected, key):
        values = np.array([float(row[key]) for row in selected if row.get(key)])
        values = values[np.isfinite(values)]
        if not len(values):
            return None
        return dict(
            n=len(values),
            mean=float(values.mean()),
            median=float(np.median(values)),
            p95=float(np.percentile(values, 95)),
            min=float(values.min()),
            max=float(values.max()),
        )

    def collection_stats(selected):
        keys = ("env_steps_per_s", "iteration_s", "failure_fraction", "episodes_ended", "episode_length_mean")
        if not selected or any(not row.get(key) for row in selected for key in keys):
            return None
        # The recorded throughput uses complete iteration time, not collection
        # time. Recover the integer transition count from that same denominator.
        transitions = [round(float(row["env_steps_per_s"]) * float(row["iteration_s"])) for row in selected]
        failures = sum(round(float(row["failure_fraction"]) * n) for row, n in zip(selected, transitions, strict=True))
        ended = sum(int(row["episodes_ended"]) for row in selected)
        lengths = sum(float(row["episode_length_mean"]) * int(row["episodes_ended"]) for row in selected)
        return dict(
            transitions=sum(transitions),
            physical_failures=failures,
            episodes_ended=ended,
            physical_failures_per_ended_episode=failures / ended if ended else None,
            mean_ended_episode_length=lengths / ended if ended else None,
            scope=(
                "Logged collection only, excluding replay prefill; "
                "random starts/noise/truncation differ from full evaluation."
            ),
        )

    timing = {}
    collection = {}
    for phase in ("world_warmup", "policy"):
        selected = [row for row in rows if row["phase"] == phase]
        if selected:
            collection[phase] = collection_stats(selected)
            stable = []
            for directory in directories:
                stable.extend([row for row in selected if row["run"] == str(directory)][5:])
            timing[phase] = dict(
                all_iterations=stats(selected, "iteration_s"),
                after_first_five=stats(stable, "iteration_s"),
                collection_s=stats(stable, "collection_s"),
                world_update_s=stats(stable, "world_update_s"),
                policy_update_s=stats(stable, "policy_update_s"),
            )
    report = dict(
        runs=[str(p) for p in directories],
        last_iteration=int(ordered[-1]["iteration"]),
        logged_iterations=len(rows),
        latest={
            k: ordered[-1].get(k)
            for k in ["reward", "world_loss", "critic_loss", "episode_length_mean", "failure_fraction"]
        },
        timing=timing,
        collection=collection,
        sum_recorded_iteration_s=sum(float(row["iteration_s"]) for row in rows),
        sum_recorded_wall_s=sum(float(row["wall_s"]) for row in rows),
        timing_scope=(
            "CUDA synchronized; iteration excludes checkpoint/logging, wall includes checkpoint but precedes "
            "CSV flush/print. Initialization/prefill is outside iterations. Stable statistics exclude the "
            "first five iterations of each phase in each run, including resumed-run compilation."
        ),
        convergence="Not inferred from training reward alone; requires repeated fixed full-motion evaluation.",
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    x = np.array([int(row["iteration"]) for row in ordered])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for axis, key, title, units in (
        (axes[0, 0], "reward", "Collected reward per control step", "reward (dt integrated)"),
        (axes[0, 1], "world_loss", "World model prediction loss", "normalized MSE"),
        (axes[1, 0], "iteration_s", "Iteration time (CUDA synchronized)", "seconds"),
        (axes[1, 1], "episode_length_mean", "Length of episodes ending in each collection", "control steps"),
    ):
        y = np.array([float(row[key]) for row in ordered])
        axis.plot(x, y, color="#315d7a", alpha=0.25, linewidth=0.6, label="per iteration")
        window = min(100, len(y))
        if window > 1:
            axis.plot(
                x[window - 1 :],
                np.convolve(y, np.ones(window) / window, mode="valid"),
                color="#315d7a",
                label=f"{window}-iteration moving mean",
            )
        if key == "iteration_s":
            axis.set_yscale("log")
        axis.set(title=title, xlabel="iteration", ylabel=units)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle(f"A3U SuperMimic • {len(directories)} run(s), through iteration {x[-1]}")
    fig.savefig(output / "training.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize([p.resolve() for p in args.runs], args.output.resolve())
