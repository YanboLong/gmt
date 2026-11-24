"""Mutually exclusive kinematic categories for whole-clip sampling metadata.

These are trajectory estimates, not semantic ground truth.  A motion keeps all
of its frames and may have nonzero fractions in several categories.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import uniform_filter1d


LABELS = {
    "walk": "步行/低速位移候选",
    "run": "跑步/高速位移候选",
    "jump": "跳跃/腾空候选（含短暂起落过渡）",
    "squat": "蹲/低姿态（含蹲行）",
    "kneel": "跪姿（单膝或双膝）",
    "floor": "坐卧/爬行等近地姿态",
    "in_place": "原地踏步/腿部活动",
    "standing": "站立/上身活动",
    "unknown": "未可靠分类/过渡",
}

# Preserve the audited November 17 rules so its per-file results can be reused.
RULES = {
    'scope': 'Kinematic estimates, not manually annotated action semantics. Categories are mutually exclusive.',
    'priority': ['floor','kneel','squat','jump','run','walk','in_place','standing','unknown'],
    'ground_z_m': 0.0,
    'foot_height': 'Lowest actual A3U collision-mesh vertex transformed by NPZ named body pose.',
    'smoothing': '0.10 s moving average for velocity; reject posture/locomotion mask runs shorter than 0.12 s.',
    'floor': 'Pelvis z <0.28 m OR (pelvis z <0.60 m AND pelvis up-axis world-Z projection <0.45).',
    'kneel': 'Either knee origin z <0.18 m with that knee flexion >1.0 rad; pelvis z <0.85 m; exclude floor.',
    'squat': 'Both knee flexions >0.80 rad, pelvis z <0.75 m, one sole <=0.10 m; exclude floor/kneel.',
    'jump': 'Both soles >0.06 m for >=0.12 s; pelvis up-axis Z >0.45, pelvis z >0.45 m; in +/-0.16 s window pelvis height range >=0.10 m and vertical speed magnitude >=0.50 m/s. Window frames with horizontal speed <1.50 m/s are jump candidates. This intentionally leaves fast airborne locomotion to run candidate.',
    'run': 'Pelvis horizontal speed >=1.50 m/s, pelvis up-axis Z >0.45, moving feet/knees; exclude prior postures.',
    'walk': 'Pelvis horizontal speed >=0.15 and <1.50 m/s, up-axis Z >0.45, one sole <=0.10 m, moving feet/knees; exclude prior postures/jump.',
    'leg_activity': 'Smoothed maximum WORLD foot speed >0.25 m/s AND maximum knee angular speed >0.15 rad/s. Root-relative foot speed alone is insufficient: stationary-foot hip shifts must not count as walking.',
    'in_place': 'Horizontal speed <0.15 m/s, world foot speed >0.25 m/s, knee angular speed >0.35 rad/s, up-axis Z >0.45, one sole <=0.10 m.',
    'standing': '(Horizontal speed <0.15 m/s OR (world foot speed <0.15 m/s AND horizontal speed <0.75 m/s)), pelvis z >=0.75 m, up-axis Z >0.45, one sole <=0.10 m; exclude earlier categories.',
    'limitations': 'Speed is a gait proxy: run-in-place/forward jumps and transitions can be ambiguous; these rules do not establish semantic ground truth. A clip may contribute frames to multiple categories. Mirrors and different dataset versions are counted separately.',
}


def segments(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return zip(edges[::2], edges[1::2])


def sustained(mask, fps, seconds=0.12):
    out = np.zeros(len(mask), dtype=bool)
    for start, end in segments(mask):
        if end - start >= math.ceil(seconds * fps):
            out[start:end] = True
    return out


def _up_row(quat):
    q = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1)


def _derivative(value, fps):
    return np.gradient(value, 1 / fps, axis=0) if len(value) > 1 else np.zeros_like(value)


def classify_motion(path, expected, geometry):
    """Return audited class frame counts, validating the indexed motion shape."""
    with np.load(path, allow_pickle=False) as data:
        fps = float(data["fps"])
        names = [str(name) for name in data["body_names"]]
        joints = [str(name) for name in data["joint_names"]]
        order = str(data["quaternion_order"].item()) if "quaternion_order" in data else "wxyz"
        if "quat_order" in data:
            short_order = str(data["quat_order"].item())
            if "quaternion_order" in data and short_order != order:
                raise ValueError("Conflicting quaternion order metadata")
            order = short_order
        pos = np.asarray(data["body_pos_w"], dtype=np.float64)
        quat = np.asarray(data["body_quat_w"], dtype=np.float64)
        jp = np.asarray(data["joint_pos"], dtype=np.float64)
    n = len(pos)
    if n != expected["frames"] or not n or not math.isclose(fps, expected["fps"]):
        raise ValueError("Motion frame count/FPS differs from index")
    if pos.shape != (n, len(names), 3) or quat.shape != (n, len(names), 4) or jp.shape != (n, len(joints)):
        raise ValueError("Invalid named motion array shape")
    if not all(np.isfinite(array).all() for array in (pos, quat, jp)) or np.any(np.linalg.norm(quat, axis=-1) <= .9):
        raise ValueError("Nonfinite motion or invalid quaternion norm")
    if order == "xyzw":
        quat = quat[..., [3, 0, 1, 2]]
    elif order != "wxyz":
        raise ValueError(f"Unsupported quaternion order: {order}")
    root = pos[:, names.index("pelvis_link")]
    up = _up_row(quat[:, names.index("pelvis_link")])[:, 2]
    foot_names = ["left_ankle_roll_Link", "right_ankle_roll_Link"]
    feet = pos[:, [names.index(name) for name in foot_names]]
    sole = []
    for side, name in enumerate(foot_names):
        row = _up_row(quat[:, names.index(name)])
        vertices = np.asarray(geometry[name], dtype=np.float64)
        sole.append((row @ vertices.T).min(axis=1) + feet[:, side, 2])
    sole = np.stack(sole, axis=1)
    knee_pos = pos[:, [names.index(name) for name in ("left_knee_Link", "right_knee_Link")]]
    knee = jp[:, [joints.index(name) for name in ("left_knee_joint", "right_knee_joint")]]
    smooth = max(1, round(.10 * fps))
    velocity = uniform_filter1d(_derivative(root, fps), size=smooth, axis=0, mode="nearest")
    speed = np.linalg.norm(velocity[:, :2], axis=-1)
    foot_v = uniform_filter1d(_derivative(feet, fps), size=smooth, axis=0, mode="nearest")
    foot_speed = np.linalg.norm(foot_v, axis=-1).max(axis=1)
    knee_speed = uniform_filter1d(np.abs(_derivative(knee, fps)), size=smooth, axis=0, mode="nearest").max(axis=1)
    leg = (foot_speed > .25) & (knee_speed > .15)
    supported, upright = sole.min(axis=1) <= .10, up > .45
    masks = {
        "floor": sustained((root[:, 2] < .28) | ((root[:, 2] < .60) & (up < .45)), fps),
        "kneel": sustained(((knee_pos[:, :, 2] < .18) & (knee > 1.)).any(axis=1) & (root[:, 2] < .85), fps),
        "squat": sustained((knee > .80).all(axis=1) & (root[:, 2] < .75) & supported, fps),
    }
    air = sustained((sole > .06).all(axis=1) & upright & (root[:, 2] > .45), fps)
    jump = np.zeros(n, dtype=bool)
    pad = round(.16 * fps)
    for start, end in segments(air):
        lo, hi = max(0, start - pad), min(n, end + pad)
        if np.ptp(root[lo:hi, 2]) >= .10 and np.abs(velocity[lo:hi, 2]).max() >= .50:
            jump[lo:hi] = True
    masks.update({
        "jump": jump & (speed < 1.50),
        "run": sustained((speed >= 1.50) & upright & leg, fps),
        "walk": sustained((speed >= .15) & (speed < 1.50) & upright & supported & leg, fps),
        "in_place": sustained((speed < .15) & (foot_speed > .25) & (knee_speed > .35) & upright & supported, fps),
        "standing": sustained(((speed < .15) | ((foot_speed < .15) & (speed < .75)))
                              & (root[:, 2] >= .75) & upright & supported, fps),
    })
    remaining = np.ones(n, dtype=bool)
    counts = {}
    for key in RULES["priority"][:-1]:
        selected = masks[key] & remaining
        counts[key] = int(selected.sum())
        remaining &= ~selected
    counts["unknown"] = int(remaining.sum())
    return {"frames_by_class": counts, "fps": fps, "frames": n}
