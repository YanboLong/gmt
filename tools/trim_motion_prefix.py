"""Trim an explicitly selected motion prefix and recompute reference velocities.

Writes a separate NPZ; the source is never overwritten. This is for known
capture/retargeting startup artifacts, not automatic filtering of fast motions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def trim_motion_prefix(source: Path, destination: Path, frames: int) -> dict:
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError("Destination must be a new file; preserve the original motion")
    with np.load(source, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    total = len(data["joint_pos"])
    fps = float(data["fps"])
    if frames < 1 or total - frames < 3 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Require a positive prefix, at least three remaining frames, and a positive FPS")
    for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w",
                "root_pos", "root_rot"):
        if key in data:
            if len(data[key]) != total:
                raise ValueError(f"Frame count mismatch: {key}")
            data[key] = data[key][frames:].copy()
    data["joint_vel"] = np.gradient(data["joint_pos"].astype(np.float64), 1 / fps, axis=0).astype(np.float32)
    data["body_lin_vel_w"] = np.gradient(data["body_pos_w"].astype(np.float64), 1 / fps, axis=0).astype(np.float32)
    q = data["body_quat_w"]
    order = str(data["quaternion_order"])
    if order == "wxyz":
        q = q[..., [1, 2, 3, 0]]
    elif order != "xyzw":
        raise ValueError(f"Unsupported quaternion order: {order}")
    r = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)
    velocity = np.empty((*r.shape[:-2], 3))
    velocity[1:-1] = Rotation.from_matrix(
        (r[2:] @ r[:-2].swapaxes(-1, -2)).reshape(-1, 3, 3)
    ).as_rotvec().reshape(velocity[1:-1].shape) * (fps / 2)
    velocity[0] = Rotation.from_matrix(r[1] @ r[0].swapaxes(-1, -2)).as_rotvec() * fps
    velocity[-1] = Rotation.from_matrix(r[-1] @ r[-2].swapaxes(-1, -2)).as_rotvec() * fps
    data["body_ang_vel_w"] = velocity.astype(np.float32)
    record = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), removed_frames=frames,
                  removed_seconds=frames / fps, original_frames=total, output_frames=total - frames)
    data["prefix_trim"] = json.dumps(record)
    temporal = json.loads(str(data.get("temporal_processing", "{}")))
    temporal["trimmed_frames"] = int(temporal.get("trimmed_frames", 0)) + frames
    temporal["velocity"] = "recomputed after prefix trim; central difference; one-sided endpoints"
    data["temporal_processing"] = json.dumps(temporal)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez_compressed(stream, **data)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(trim_motion_prefix(args.source, args.destination, args.frames), indent=2))
