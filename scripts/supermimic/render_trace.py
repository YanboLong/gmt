"""Render recorded C++ deployment states and their reference as a CPU skeleton GIF.

This performs forward kinematics only. It never advances or re-runs a simulator.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_bootstrap.setup()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.animation import FuncAnimation, PillowWriter
from whole_body_tracking.supermimic.mdp.kinematics import A3UKinematics

EDGES = ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10), (7, 11), (11, 12), (12, 13))
BODY_NAMES = (
    "pelvis_link",
    "left_hip_roll_Link",
    "left_knee_Link",
    "left_ankle_roll_Link",
    "right_hip_roll_Link",
    "right_knee_Link",
    "right_ankle_roll_Link",
    "torso_Link",
    "left_shoulder_roll_Link",
    "left_elbow_Link",
    "left_wrist_yaw_Link",
    "right_shoulder_roll_Link",
    "right_elbow_Link",
    "right_wrist_yaw_Link",
)


def render(runs, output, fps):
    if not 1 <= len(runs) <= 3 or not 1 <= fps <= 50:
        raise ValueError("Choose 1–3 runs and 1–50 frames per second")
    if output.suffix != ".gif" or output.exists() or output.with_suffix(".png").exists():
        raise ValueError("Use a new .gif output path")
    reports = [json.loads((run / "evaluation.json").read_text()) for run in runs]
    if len({report["motion"] for report in reports}) != 1:
        raise ValueError("A comparison must use the same reference motion")
    if any(report["initialization"] != "reference" or report["align_heading"] for report in reports):
        raise ValueError("This replay requires reference initialization without heading realignment")
    duration = reports[0]["reference_duration_s"]
    times = np.arange(0, duration + 1e-7, 1 / fps)
    with np.load(reports[0]["motion"], allow_pickle=False) as data:
        body_ids = [data["body_names"].tolist().index(name) for name in BODY_NAMES]
        positions = data["body_pos_w"][:, body_ids]
        ref_times = np.arange(len(positions)) / float(data["fps"])
        reference = np.stack(
            [np.interp(times, ref_times, positions[:, body, axis]) for body in range(14) for axis in range(3)], -1
        ).reshape(-1, 14, 3)
    origin = reference[0, 0].copy()
    origin[2] = 0
    reference -= origin
    trajectories = []
    for run in runs:
        config = yaml.safe_load((run / "controller.yaml").read_text())
        policy = config["MotionTrackingRLConfig"]
        if "control" in policy and "action_idx" in policy["control"]:
            robot = yaml.safe_load((run / config["RobotConfig"]).read_text())
            names = [robot["joints"][index] for index in policy["control"]["action_idx"]]
        else:
            names = policy["joints"]
        with (run / "trace.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        first = next(i for i, row in enumerate(rows) if row["mode"].upper() == "TRACK")
        rows = rows[first:]
        actual_times = np.array([float(row["time"]) - float(rows[0]["time"]) for row in rows])
        if actual_times[-1] < duration - 1e-6:
            raise ValueError("Trace does not cover the full reference")
        ids = np.searchsorted(actual_times, times).clip(0, len(rows) - 1)
        previous = np.maximum(ids - 1, 0)
        ids = np.where(np.abs(actual_times[previous] - times) < np.abs(actual_times[ids] - times), previous, ids)
        selected = [rows[i] for i in ids]
        q = torch.tensor([[float(row["q:" + name]) for name in names] for row in selected])
        root = torch.zeros(len(selected), 13)
        root[:, :7] = torch.tensor(
            [
                [
                    float(row[key])
                    for key in ("base_x", "base_y", "base_z", "pelvis:qx", "pelvis:qy", "pelvis:qz", "pelvis:qw")
                ]
                for row in selected
            ]
        )
        with torch.no_grad():
            positions = A3UKinematics(names, BODY_NAMES)(root, q, torch.zeros_like(q))[..., :3].numpy()
        trajectories.append(positions - origin)
    all_points = np.concatenate([reference, *trajectories]).reshape(-1, 3)
    center = (all_points.min(0) + all_points.max(0)) / 2
    half = max(float(np.ptp(all_points[:, 0])), float(np.ptp(all_points[:, 1])), 1.3) / 2 + 0.1
    upper = max(1.6, float(all_points[:, 2].max()) + 0.1)
    fig = plt.figure(figsize=(max(6, 5 * len(runs)), 5.5), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.35, h_pad=0.1)
    artists, axes = [], []
    for i, _ in enumerate(runs):
        axis = fig.add_subplot(1, len(runs), i + 1, projection="3d")
        axes.append(axis)
        axis.set(
            xlim=(center[0] - half, center[0] + half),
            ylim=(center[1] - half, center[1] + half),
            zlim=(-0.1, upper),
            xlabel="x (m)",
            ylabel="y (m)",
            zlabel="z (m)",
        )
        axis.set_box_aspect((2 * half, 2 * half, upper + 0.1))
        axis.view_init(elev=19, azim=-57)
        reference_lines = [axis.plot([], [], [], "--", color="#777777", lw=1.4)[0] for _ in EDGES]
        actual_lines = [
            axis.plot([], [], [], color="#bd573c" if i else "#316b8d", lw=2.7, marker="o", markersize=3)[0]
            for _ in EDGES
        ]
        artists.append((reference_lines, actual_lines))
    fig.suptitle(
        "Recorded C++ MuJoCo state replay • dashed = reference\n"
        "Shared world coordinates • reconstructed from saved trace",
        fontsize=10,
    )

    def update(frame):
        for i, (reference_lines, actual_lines) in enumerate(artists):
            for lines, points in ((reference_lines, reference[frame]), (actual_lines, trajectories[i][frame])):
                for line, edge in zip(lines, EDGES, strict=True):
                    pair = points[list(edge)]
                    line.set_data_3d(pair[:, 0], pair[:, 1], pair[:, 2])
            report = reports[i]
            failed = report["first_failure_s"] is not None and times[frame] >= report["first_failure_s"]
            axes[i].set_title(
                f"Iteration {report['iteration']} • {times[frame]:.2f}s" + (" • failed" if failed else ""), fontsize=10
            )
        return [line for pair in artists for lines in pair for line in lines]

    output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=len(times), interval=1000 / fps, blit=False)
    animation.save(output, writer=PillowWriter(fps=fps), dpi=85)
    update(len(times) - 1)
    fig.savefig(output.with_suffix(".png"), dpi=130)
    plt.close(fig)
    output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                runs=list(map(str, runs)),
                frames=len(times),
                fps=fps,
                xy_origin=origin.tolist(),
                note="Recorded trace positions reconstructed with A3U FK; this is not a fresh simulation.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    render([p.resolve() for p in args.runs], args.output.resolve(), args.fps)
