"""Plot saved C++ deployment traces without running the simulator."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def columns(path, keys, *, from_track=False):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if from_track:
        first = next(i for i, row in enumerate(rows) if row["mode"].upper() == "TRACK")
        rows = rows[first:]
    return np.array([[float(row[key]) for key in keys] for row in rows])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("suite", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
report = json.loads((args.suite / "summary.json").read_text())
assert len(report["motions"]) == 8
assert not args.output.exists(), args.output
fig, axes = plt.subplots(4, 2, figsize=(11, 12), layout="constrained")
for axis, row in zip(axes.flat, report["motions"], strict=True):
    assert row["initialization"] == "reference" and not row["align_heading"]
    name = row["name"]
    actual = columns(args.suite / name / "trace.csv", ["time", "base_x", "base_y"], from_track=True)
    actual[:, 0] -= actual[0, 0]
    actual = actual[actual[:, 0] <= row["reference_duration_s"] + 1e-7]
    assert actual[-1, 0] >= row["reference_duration_s"] - 1e-6
    reference = columns(args.suite / (name + "_bundle") / "motion.csv", ["time", "root_x", "root_y"])
    origin = reference[0, 1:]
    actual[:, 1:] -= origin
    reference[:, 1:] -= origin
    axis.plot(reference[:, 1], reference[:, 2], "--", color="#777777", lw=2, label="Reference")
    failure = row["first_failure_s"]
    end = len(actual) if failure is None else int(np.searchsorted(actual[:, 0], failure)) + 1
    axis.plot(actual[:end, 1], actual[:end, 2], color="#2c719a", lw=1.8, label="C++ deployment")
    if failure is not None:
        axis.plot(actual[end - 1 :, 1], actual[end - 1 :, 2], color="#ba624a", lw=1, alpha=0.7)
        axis.scatter(actual[end - 1, 1], actual[end - 1, 2], color="#ba624a", marker="x", s=50)
    axis.scatter(0, 0, color="black", s=15, zorder=5)
    status = "completed" if row["completed"] else f"failed at {failure:.3f}s"
    axis.set_title(f"{name} • {status}\nRoot XYZ RMSE: {row['root_position_rmse_m_before_failure']:.3f} m", fontsize=10)
    axis.set(xlabel="X from reference start (m)", ylabel="Y from reference start (m)")
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.2)
    axis.margins(0.15)
axes[0, 0].legend(fontsize=9)
iteration = report["motions"][0]["iteration"]
fig.suptitle(
    f"A3U SuperMimic • checkpoint {iteration} • original-model C++ MuJoCo traces\n"
    "XY tracks; XYZ RMSE ends at first failure. Red = after failure. No heading alignment.",
    fontsize=12,
)
fig.savefig(args.output, dpi=150)
plt.close(fig)
print(args.output)
