"""Plot completed fixed evaluations, deployment diagnostics and recorded stage timing."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiment import read_report


def plot(manifest, output):
    evidence = json.loads(manifest.read_text())
    checkpoints = sorted(evidence["checkpoints"], key=lambda row: row["iteration"])
    records, inventory, protocol, deployment_inventory = [], None, None, None
    for checkpoint in checkpoints:
        report = read_report(Path(checkpoint["report"]))
        if report["summary"]["checkpoint"] != checkpoint["checkpoint"]:
            raise ValueError("Evaluation report and manifest checkpoints differ")
        current = [(row["motion_file"], row["frames"]) for row in report["motions"]]
        current_protocol = (report["summary"]["seed"], report["summary"]["protocol"])
        if inventory is not None and (current != inventory or current_protocol != protocol):
            raise ValueError("Do not combine different evaluation inventories or protocols")
        inventory, protocol = current, current_protocol
        iteration = checkpoint["iteration"]
        run = Path(checkpoint["checkpoint"]).parent
        completion = json.loads((run / "completion.json").read_text())
        if completion["iteration"] != iteration:
            raise ValueError("Evaluation iteration differs from completed stage")
        with (run / "metrics.csv").open() as stream:
            rows = [row for row in csv.DictReader(stream) if row["phase"] == "policy"][5:]
        timings = np.array([float(row["iteration_s"]) for row in rows])
        if not len(timings) or not np.isfinite(timings).all():
            raise ValueError("Missing or nonfinite policy timing")
        deployment_path = manifest.parent / f"deploy_suite_{iteration}/summary.json"
        deployment = json.loads(deployment_path.read_text())
        suite = json.loads(Path(deployment["suite"]).read_text())
        if deployment["checkpoint"] != checkpoint["checkpoint"] or [
            (row["name"], row["motion"]) for row in deployment["motions"]
        ] != [(row["name"], row["motion_file"]) for row in suite["motions"]]:
            raise ValueError("Deployment evaluation is incomplete or uses another checkpoint")
        clips = [(row["name"], row["motion"]) for row in deployment["motions"]]
        if deployment_inventory is not None and clips != deployment_inventory:
            raise ValueError("Do not combine different deployment diagnostic suites")
        deployment_inventory = clips
        records.append(
            dict(
                iteration=iteration,
                mean_normalized_return=report["summary"]["mean_normalized_return"],
                motions=report["summary"]["motions"],
                failed=report["summary"]["failed"],
                deployment_completed=deployment["completed"],
                deployment_motions=len(deployment["motions"]),
                stable_iteration_mean_s=float(timings.mean()),
                stable_iteration_p95_s=float(np.percentile(timings, 95)),
                training_loop_s=completion["learn_wall_s"],
                evaluation_report=checkpoint["report"],
                deployment_report=str(deployment_path.resolve()),
            )
        )
    if not records or len({row["iteration"] for row in records}) != len(records):
        raise ValueError("Need unique completed evaluation points")
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(
        records=records,
        protocol=evidence.get("protocol"),
        assessment=evidence.get("assessment"),
        notes=[
            "Fixed full-library evaluations; this is not a held-out benchmark.",
            "Deployment uses the original model and fixed diagnostic clips, not the parameter variants.",
            "Timing excludes the first five policy iterations of each run; P95 is not a confidence interval.",
        ],
    )
    (output / "evaluation_progress.json").write_text(json.dumps(payload, indent=2) + "\n")
    x = np.array([row["iteration"] for row in records])
    label_indices = set(np.linspace(0, len(records) - 1, min(9, len(records)), dtype=int))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    series = (
        (axes[0, 0], "mean_normalized_return", "Full-library normalized return", "return", "{:.4f}"),
        (axes[0, 1], "failed", f"Failed full clips (of {records[0]['motions']})", "clips", "{:d}"),
        (axes[1, 0], "deployment_completed", "Original-model deployment diagnostics", "completed clips", "{:d}"),
    )
    for axis, key, title, unit, fmt in series:
        values = [row[key] for row in records]
        axis.plot(x, values, "o-", color="#316b8d")
        for index, (at, value) in enumerate(zip(x, values, strict=True)):
            if index not in label_indices:
                continue
            offset = 9 + (12 if key == "mean_normalized_return" and index % 2 else 0)
            axis.annotate(
                fmt.format(value), (at, value), xytext=(0, offset), textcoords="offset points", ha="center", fontsize=8
            )
        axis.set(title=title, ylabel=unit)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 1].set_ylim(0, max(10, max(row["failed"] for row in records) * 1.3))
    count = max(row["deployment_motions"] for row in records)
    axes[1, 0].set_ylim(0, count + 1)
    axes[1, 0].set_yticks(range(count + 1))
    axes[1, 0].set_title(f"Original-model deployment ({count} fixed clips)")
    axes[1, 1].plot(x, [r["stable_iteration_mean_s"] for r in records], "o-", label="mean", color="#316b8d")
    axes[1, 1].plot(x, [r["stable_iteration_p95_s"] for r in records], "s--", label="P95", color="#bc553c")
    axes[1, 1].set(
        title="Policy iteration time by completed stage",
        ylabel="seconds",
        ylim=(0, 1.15 * max(r["stable_iteration_p95_s"] for r in records)),
    )
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.set_xlabel("checkpoint iteration")
        ticks = x[sorted(label_indices)]
        axis.set_xticks(ticks, [f"{at / 1000:g}k" for at in ticks])
        axis.grid(alpha=0.2)
        axis.margins(x=0.15)
    fig.suptitle("A3U SuperMimic • completed stages only • fixed evaluation protocols")
    fig.savefig(output / "evaluation_progress.png", dpi=150)
    plt.close(fig)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.manifest.resolve(), args.output.resolve())
