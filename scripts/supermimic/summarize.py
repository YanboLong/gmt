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
        keys = ("env_steps_per_s", "iteration_s", "failure_fraction", "episodes_ended")
        if not selected or any(not row.get(key) for row in selected for key in keys):
            return None
        # The recorded throughput uses complete iteration time, not collection
        # time. Recover the integer transition count from that same denominator.
        transitions = [round(float(row["env_steps_per_s"]) * float(row["iteration_s"])) for row in selected]
        failures = sum(round(float(row["failure_fraction"]) * n) for row, n in zip(selected, transitions, strict=True))
        ended = sum(int(float(row["episodes_ended"])) for row in selected)
        # Only the legacy column describes this collection's completed episodes.
        # Current mean_episode_length is a rolling window, often overlapping
        # many rows; weighting it by episodes_ended would invent episode totals.
        has_collection_lengths = all(row.get("episode_length_mean") for row in selected)
        lengths = sum(float(row["episode_length_mean"]) * int(float(row["episodes_ended"]))
                      for row in selected) if has_collection_lengths else None
        return dict(
            transitions=sum(transitions),
            physical_failures=failures,
            episodes_ended=ended,
            physical_failures_per_ended_episode=failures / ended if ended else None,
            mean_ended_episode_length=lengths / ended if lengths is not None and ended else None,
            episode_length_scope=(
                "Legacy per-collection completed-episode means, weighted by their episode counts."
                if has_collection_lengths else
                "Unavailable: current mean_episode_length is a rolling completed-episode window, not per-collection."
            ),
            scope=(
                "Counts reconstructed from logged failure_fraction, throughput, iteration time and ended counts; "
                "all logged collections (including repeated iterations after resume), excluding replay prefill; "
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
            for k in ["reward", "mean_step_reward", "mean_reward", "world_loss", "critic_loss",
                      "episode_length_mean", "mean_episode_length", "failure_fraction", "episode_failure_rate",
                      "mean_action_std", "mean_noise_std"]
        },
        metric_semantics={
            "reward": "Legacy mean reward per control step; not episode return.",
            "mean_step_reward": "Current mean reward per control step.",
            "mean_reward": "Mean undiscounted return over the recent completed-episode window.",
            "episode_length_mean": "Legacy mean length of episodes ending in this collection.",
            "mean_episode_length": "Current mean length over the recent completed-episode window.",
            "episode_failure_rate": "Current failure fraction over the recent completed-episode window; not collection counts.",
            "failure_fraction": "Physical terminations divided by collected environment transitions.",
            "mean_action_std": "Mean per-action population std of raw actor outputs across collected environments and time.",
            "mean_noise_std": "Historical exploration distribution std; not empirical actor-output std.",
        },
        logged_rolling_window_statistics={
            key: stats(ordered, key) for key in ("mean_reward", "mean_episode_length", "episode_failure_rate")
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
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")

    def values(key, fallback=None):
        return np.array([float(row.get(key) or (row.get(fallback) if fallback else None) or "nan")
                         for row in ordered])

    def plot(axis, y, label, color="#315d7a"):
        if not np.isfinite(y).any():
            return False
        axis.plot(x, y, color=color, alpha=0.3, linewidth=0.6, label=label)
        window = min(100, len(y))
        if window > 1:
            axis.plot(
                x[window - 1 :],
                np.convolve(y, np.ones(window) / window, mode="valid"),
                color=color,
                label=f"{label}: {window}-iteration moving mean",
            )
        return True

    for axis, title, units, series in (
        (axes[0, 0], "Collected mean reward per control step", "reward (dt integrated)",
         [(values("mean_step_reward", "reward"), "collection mean", "#315d7a")]),
        (axes[0, 1], "Mean episode return: recent completed episodes", "undiscounted return",
         [(values("mean_reward"), "rolling episode-window mean", "#315d7a")]),
        (axes[1, 0], "World model training loss", "loss",
         [(values("world_loss"), "per iteration", "#315d7a")]),
        (axes[1, 1], "Iteration time (CUDA synchronized)", "seconds",
         [(values("iteration_s"), "per iteration", "#315d7a")]),
        (axes[2, 0], "Episode length: separate recorded populations", "control steps",
         [(values("mean_episode_length"), "recent completed episodes (rolling)", "#315d7a"),
          (values("episode_length_mean"), "episodes ending in collection (legacy)", "#bd7135")]),
        (axes[2, 1], "Raw actor output spread before noise and clipping", "mean per-action population std",
         [(values("mean_action_std"), "collected actor outputs", "#315d7a")]),
    ):
        available = [plot(axis, y, label, color) for y, label, color in series]
        if axis is axes[1, 1]:
            axis.set_yscale("log")
        axis.set(title=title, xlabel="iteration", ylabel=units)
        axis.grid(alpha=0.2)
        if any(available):
            axis.legend(fontsize=7)
        else:
            axis.text(0.5, 0.5, "Not recorded in these CSVs", transform=axis.transAxes, ha="center")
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
