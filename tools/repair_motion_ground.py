"""Offline contact-aware A3U ground repair. Uses the training USD collision geometry.

The optimizer changes pelvis height and leg joints, preserves the root XY/heading
and upper-body joints, and penalizes motion of the original foot contact points.
Sparse trajectory QPs enforce joint bounds and smooth corrections. This is a
kinematic repair, not proof of dynamic balance or self-collision freedom.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_motion_data import Geometry


def solve_qp(hessian, linear, matrix, lower, upper, initial=None):
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.triu(hessian, format="csc"),
        q=linear,
        A=matrix.tocsc(),
        l=lower,
        u=upper,
        verbose=False,
        eps_abs=2e-7,
        eps_rel=2e-7,
        max_iter=30000,
        polishing=True,
    )
    if initial is not None:
        solver.warm_start(x=initial)
    result = solver.solve(raise_error=False)
    if result.info.status_val not in (1, 2):
        raise RuntimeError(f"Ground-repair QP: {result.info.status}")
    return result.x


def smooth_matrix(n, fps):
    d1 = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csc") * fps
    d2 = (
        sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n), format="csc")
        * fps**2
    )
    return sparse.eye(n, format="csc") + 0.015 * d1.T @ d1 + 0.0002 * d2.T @ d2, d1


def smooth_lift(clearance, fps, margin=0.002):
    required = np.maximum(margin - clearance, 0)
    if not required.any():
        return required
    n = len(clearance)
    h, d1 = smooth_matrix(n, fps)
    a = sparse.vstack((sparse.eye(n), d1), format="csc")
    lower = np.r_[required, np.full(n - 1, -0.8)]
    upper = np.r_[np.full(n, max(required.max() + 0.1, 0.4)), np.full(n - 1, 0.8)]
    lift = solve_qp(2 * h, np.zeros(n), a, lower, upper)
    # Roundoff protection, not a replacement for temporal optimization.
    return np.maximum(lift, required)


class RepairGeometry(Geometry):
    def prepare(self, names):
        self.names = names
        self.leg_indices = [
            i for i, name in enumerate(names) if any(part in name for part in ("hip_", "knee_", "ankle_"))
        ]
        self.leg_nodes = [next(i for i, j in enumerate(self.joints, 1) if j[1] == names[k]) for k in self.leg_indices]
        self.parents = [-1] + [j[0] for j in self.joints]
        self.ancestors = np.zeros((len(self.nodes), len(self.leg_nodes)))
        for node in range(len(self.nodes)):
            current = node
            while current:
                if current in self.leg_nodes:
                    self.ancestors[node, self.leg_nodes.index(current)] = 1
                current = self.parents[current]
        joints = {j.get("name"): j for j in ET.parse(self.urdf).getroot().findall("joint")}
        self.limits = np.array(
            [[float(joints[names[i]].find("limit").get(k)) for k in ("lower", "upper")] for i in self.leg_indices]
        )
        self.feet = [self.nodes.index(side + "_ankle_roll_Link") for side in ("left", "right")]

    def surface(self, pos, rot, samples=1):
        """Exact lowest world point of every collider (support mapping)."""
        points = np.empty((len(pos), len(self.colliders), samples, 3))
        for i, g in enumerate(self.colliders):
            node = g["node"]
            if g["kind"] == "mesh":
                vertices = g["vertices"]
                heights = rot[:, node, 2] @ vertices.T
                selected = (
                    np.argmin(heights, axis=1)[:, None]
                    if samples == 1
                    else np.argpartition(heights, samples - 1, axis=1)[:, :samples]
                )
                points[:, i] = pos[:, node, None] + np.einsum("nij,nkj->nki", rot[:, node], vertices[selected])
            else:
                center = pos[:, node] + np.einsum("nij,j->ni", rot[:, node], g["center"])
                axis = np.einsum("nij,j->ni", rot[:, node], g["axis"])
                radial = np.array([0.0, 0.0, 1.0]) - axis[:, 2:3] * axis
                radial /= np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-12)
                point = center - g["half_height"] * np.sign(axis[:, 2:3]) * axis - g["radius"] * radial
                points[:, i] = point[:, None]
        return points[:, :, 0] if samples == 1 else points.reshape(len(pos), -1, 3)

    def jacobian(self, points, nodes, pos, rot):
        axes = np.stack(
            [np.einsum("nij,j->ni", rot[:, node], self.joints[node - 1][-1]) for node in self.leg_nodes], axis=1
        )
        lever = points[:, :, None, :] - pos[:, None, self.leg_nodes, :]
        dq = np.cross(axes[:, None], lever) * self.ancestors[nodes][None, :, :, None]
        jac = np.zeros((*points.shape, len(self.leg_indices) + 1))
        jac[:, :, 2, 0] = 1
        jac[:, :, :, 1:] = dq.transpose(0, 1, 3, 2)
        return jac

    def evaluate(self, q, root_pos, root_rot, correction):
        adjusted_q, adjusted_root = q.copy(), root_pos.copy()
        adjusted_root[:, 2] += correction[:, 0]
        adjusted_q[:, self.leg_indices] += correction[:, 1:]
        pos, rot = self.fk(adjusted_q, self.names, adjusted_root, root_rot)
        return pos, rot, self.surface(pos, rot)


def optimize_legs(g, q, root_pos, root_rot, fps, margin=0.002, iterations=20):
    n, v = len(q), len(g.leg_indices) + 1
    zero = np.zeros((n, v))
    original_pos, original_rot, original_surface = g.evaluate(q, root_pos, root_rot, zero)
    height = original_surface[:, :, 2].min(1)
    x = zero.copy()
    x[:, 0] = smooth_lift(height, fps, margin)
    foot_local, foot_target, foot_weights = [], [], []
    for node in g.feet:
        ids = [i for i, geom in enumerate(g.colliders) if geom["node"] == node]
        candidates = original_surface[:, ids]
        foot = candidates[np.arange(n), candidates[:, :, 2].argmin(1)]
        local = np.einsum("nji,nj->ni", original_rot[:, node], foot - original_pos[:, node])
        target = foot.copy()
        target[:, 2] = np.maximum(target[:, 2], margin)
        foot_local.append(local)
        foot_target.append(target)
        foot_weights.append(np.where(foot[:, 2] < 0.03, 1 / 0.008**2, 1 / 0.06**2))
    foot_local = np.stack(foot_local, 1)
    foot_target = np.stack(foot_target, 1)
    weights = np.repeat(np.stack(foot_weights, 1), 3, axis=1).reshape(-1)
    smooth, d1 = smooth_matrix(n, fps)
    precision = np.r_[1 / 0.06**2, np.full(v - 1, 1 / 0.25**2)]
    base_h = 2 * sparse.kron(smooth, sparse.diags(precision), format="csc")
    velocity = sparse.kron(d1, sparse.eye(v), format="csc")
    speed = np.tile(np.r_[0.8, np.full(v - 1, 2.5)], n - 1)
    leg_colliders = [i for i, geom in enumerate(g.colliders) if g.ancestors[geom["node"]].any()]
    fixed_colliders = [i for i in range(len(g.colliders)) if i not in leg_colliders]
    # All other bodies depend only on the upward root translation; one bound
    # replaces their duplicate collision rows without changing feasibility.
    root_lower = np.maximum(margin - original_surface[:, fixed_colliders, 2].min(1), 0)
    lower = np.c_[root_lower, np.maximum(g.limits[:, 0] - q[:, g.leg_indices], -0.8)]
    upper = np.c_[np.full(n, 0.4), np.minimum(g.limits[:, 1] - q[:, g.leg_indices], 0.8)]
    # Accommodate float32 input values at exact URDF limits without forcing drift.
    lower[:, 1:] = np.minimum(lower[:, 1:], 0)
    upper[:, 1:] = np.maximum(upper[:, 1:], 0)
    nodes = [g.colliders[i]["node"] for i in leg_colliders for _ in range(4)]
    log = []
    for iteration in range(iterations):
        pos, rot, surface = g.evaluate(q, root_pos, root_rot, x)
        feet = pos[:, g.feet] + np.einsum("nfij,nfj->nfi", rot[:, g.feet], foot_local)
        fj = g.jacobian(feet, g.feet, pos, rot).reshape(n, 6, v)
        j = sparse.block_diag(list(fj), format="csc")
        offset = (feet - foot_target).reshape(-1) - j @ x.reshape(-1)
        weighted_j = sparse.diags(weights) @ j
        hessian = base_h + 2 * j.T @ weighted_j
        linear = 2 * j.T @ (weights * offset)
        constraints_surface = g.surface(pos, rot, samples=4).reshape(n, len(g.colliders), 4, 3)
        constraints_surface = constraints_surface[:, leg_colliders].reshape(n, -1, 3)
        cj = g.jacobian(constraints_surface, nodes, pos, rot)[:, :, 2]
        collision = sparse.block_diag(list(cj), format="csc")
        clearance_target = margin - constraints_surface[:, :, 2].reshape(-1) + collision @ x.reshape(-1)
        trust = np.r_[0.04, np.full(v - 1, 0.18)]
        lo = np.maximum(lower, x - trust).reshape(-1)
        hi = np.minimum(upper, x + trust).reshape(-1)
        a = sparse.vstack((collision, sparse.eye(n * v), velocity), format="csc")
        constraint_lower = np.r_[clearance_target, lo, -speed]
        constraint_upper = np.r_[np.full(len(clearance_target), np.inf), hi, speed]
        updated = solve_qp(hessian, linear, a, constraint_lower, constraint_upper, x.reshape(-1)).reshape(n, v)
        change = np.max(np.abs(updated - x))
        x = updated
        new_surface = g.evaluate(q, root_pos, root_rot, x)[2]
        log.append(dict(iteration=iteration, max_change=float(change), min_clearance=float(new_surface[:, :, 2].min())))
        if change < 2e-5 and new_surface[:, :, 2].min() > margin - 2e-5:
            break
    return x, log


def load_motion(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    names, bodies = list(arrays["joint_names"].astype(str)), list(arrays["body_names"].astype(str))
    root = bodies.index("pelvis_link")
    order = str(arrays["quaternion_order"].item())
    quat = arrays["body_quat_w"][:, root].astype(np.float64)
    if order == "wxyz":
        quat = quat[:, [1, 2, 3, 0]]
    elif order != "xyzw":
        raise ValueError(f"Unsupported quaternion order {order}")
    return (
        arrays,
        names,
        bodies,
        arrays["joint_pos"].astype(np.float64),
        arrays["body_pos_w"][:, root].astype(np.float64),
        Rotation.from_quat(quat).as_matrix(),
    )


def trajectory_geometry(g, q, root, rotation):
    positions, rotations, surfaces = [], [], []
    for begin in range(0, len(q), 512):
        sl = slice(begin, begin + 512)
        pos, rot = g.fk(q[sl], g.names, root[sl], rotation[sl])
        positions.append(pos)
        rotations.append(rot)
        surfaces.append(g.surface(pos, rot))
    return tuple(np.concatenate(x) for x in (positions, rotations, surfaces))


def interpolation_clearance(g, q, root, rotation):
    delta = Rotation.from_matrix(rotation[1:] @ rotation[:-1].transpose(0, 2, 1)).as_rotvec()
    heights = []
    for t in (0.25, 0.5, 0.75):
        ri = Rotation.from_rotvec(t * delta).as_matrix() @ rotation[:-1]
        surfaces = trajectory_geometry(g, (1 - t) * q[:-1] + t * q[1:], (1 - t) * root[:-1] + t * root[1:], ri)[2]
        heights.append(surfaces[:, :, 2].min(1))
    return np.min(heights, axis=0)


def angular_velocity(rotations, fps):
    result = np.empty((*rotations.shape[:-2], 3))
    result[1:-1] = Rotation.from_matrix(
        (rotations[2:] @ rotations[:-2].swapaxes(-1, -2)).reshape(-1, 3, 3)
    ).as_rotvec().reshape(result[1:-1].shape) * (fps / 2)
    result[0] = Rotation.from_matrix(rotations[1] @ rotations[0].swapaxes(-1, -2)).as_rotvec() * fps
    result[-1] = Rotation.from_matrix(rotations[-1] @ rotations[-2].swapaxes(-1, -2)).as_rotvec() * fps
    return result


def contact_errors(g, original, corrected):
    errors = []
    for node in g.feet:
        ids = [i for i, geom in enumerate(g.colliders) if geom["node"] == node]
        pts = original[2][:, ids]
        target = pts[np.arange(len(pts)), pts[:, :, 2].argmin(1)]
        contact = target[:, 2] < 0.03
        local = np.einsum("nji,nj->ni", original[1][:, node], target - original[0][:, node])
        actual = corrected[0][:, node] + np.einsum("nij,nj->ni", corrected[1][:, node], local)
        errors.extend(np.linalg.norm(actual[contact] - target[contact], axis=-1).tolist())
    return float(np.mean(errors)) if errors else 0.0, float(max(errors)) if errors else 0.0


def repair_file(source, destination, backup, g):
    started = time.monotonic()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if backup.exists():
        if hashlib.sha256(backup.read_bytes()).hexdigest() != source_hash:
            raise ValueError(f"Backup differs: {backup}")
    else:
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, backup)
    if hashlib.sha256(backup.read_bytes()).hexdigest() != source_hash:
        raise ValueError(f"Backup verification failed: {backup}")
    arrays, names, bodies, q, root, rotation = load_motion(source)
    fps = float(arrays["fps"])
    g.prepare(names)
    original = trajectory_geometry(g, q, root, rotation)
    before = original[2][:, :, 2].min(1)
    original_mid = interpolation_clearance(g, q, root, rotation)
    report = dict(
        input_sha256=source_hash,
        backup=str(backup.resolve()),
        frames=len(q),
        fps=fps,
        before_min_clearance_m=float(before.min()),
        before_penetrating_frames=int((before < 0).sum()),
        before_frames_below_5mm=int((before < -0.005).sum()),
        before_interpolated_min_clearance_m=float(original_mid.min()),
        modified=False,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if min(before.min(), original_mid.min()) >= 0:
        shutil.copy2(source, destination)
        report.update(
            output_sha256=source_hash,
            after_min_clearance_m=float(before.min()),
            interpolated_min_clearance_m=float(original_mid.min()),
            after_penetrating_frames=0,
            elapsed_s=time.monotonic() - started,
        )
        return report
    margin = 0.002
    leg_colliders = [i for i, geom in enumerate(g.colliders) if g.ancestors[geom["node"]].any()]
    if original[2][:, leg_colliders, 2].min() < -0.03:
        correction, log = optimize_legs(g, q, root, rotation, fps, margin)
        method = "leg_ik_and_root_height"
    else:
        correction = np.zeros((len(q), len(g.leg_indices) + 1))
        correction[:, 0] = smooth_lift(before, fps, margin)
        log = []
        method = "smooth_root_height"
    adjusted_q = q.copy()
    adjusted_root = root.copy()
    adjusted_q[:, g.leg_indices] += correction[:, 1:]
    adjusted_root[:, 2] += correction[:, 0]
    leg_q = adjusted_q[:, g.leg_indices]
    limit_violation = float(np.maximum(g.limits[:, 0] - leg_q, leg_q - g.limits[:, 1]).max())
    if limit_violation > 1e-4:
        raise ValueError(f"QP leg joint limit violation: {limit_violation} rad")
    # Some source files round the knee limit upward by 2.6e-6 radians.
    # Project only roundoff-scale violations, before collision/velocity recomputation.
    adjusted_q[:, g.leg_indices] = np.clip(leg_q, g.limits[:, 0], g.limits[:, 1])
    # Remove nonlinear SQP residuals with the smallest smooth upward correction.
    poses = trajectory_geometry(g, adjusted_q, adjusted_root, rotation)
    polish = smooth_lift(poses[2][:, :, 2].min(1), fps, margin)
    adjusted_root[:, 2] += polish
    # Also test interior points of every interpolation interval, not just samples.
    mid_clearance = interpolation_clearance(g, adjusted_q, adjusted_root, rotation)
    if mid_clearance.min() < margin:
        need = np.maximum(margin - mid_clearance, 0)
        frame_need = np.maximum(np.r_[need, 0], np.r_[0, need])
        adjusted_root[:, 2] += smooth_lift(margin - frame_need, fps, margin)
    # Validation must see exactly the float32 values that will be stored.
    adjusted_q = adjusted_q.astype(np.float32).astype(np.float64)
    adjusted_root = adjusted_root.astype(np.float32).astype(np.float64)
    poses = trajectory_geometry(g, adjusted_q, adjusted_root, rotation)
    after = poses[2][:, :, 2].min(1)
    mid_clearance = interpolation_clearance(g, adjusted_q, adjusted_root, rotation)
    if min(after.min(), mid_clearance.min()) < margin - 5e-6:
        raise ValueError("Ground clearance failed after float32/interpolation validation")
    legs = adjusted_q[:, g.leg_indices]
    if np.maximum(g.limits[:, 0] - legs, legs - g.limits[:, 1]).max() > 1e-6:
        raise ValueError("Repaired leg exceeds URDF joint limits")
    selected = [g.nodes.index(b) for b in bodies]
    body_pos = poses[0][:, selected]
    body_rot = poses[1][:, selected]
    quats = Rotation.from_matrix(body_rot.reshape(-1, 3, 3)).as_quat().reshape(len(q), len(bodies), 4)
    # Quaternion sign continuity is necessary for interpolation and downstream readers.
    signs = np.where(np.sum(quats[1:] * quats[:-1], axis=-1) < 0, -1.0, 1.0)
    quats[1:] *= np.cumprod(signs, axis=0)[:, :, None]
    if str(arrays["quaternion_order"].item()) == "wxyz":
        quats = quats[:, :, [3, 0, 1, 2]]
    arrays.update(
        joint_pos=adjusted_q.astype(np.float32),
        joint_vel=np.gradient(adjusted_q, 1 / fps, axis=0).astype(np.float32),
        body_pos_w=body_pos.astype(np.float32),
        body_quat_w=quats.astype(np.float32),
        body_lin_vel_w=np.gradient(body_pos, 1 / fps, axis=0).astype(np.float32),
        body_ang_vel_w=angular_velocity(body_rot, fps).astype(np.float32),
        body_velocity_reference=np.array("link"),
    )
    root_index = bodies.index("pelvis_link")
    arrays["root_pos"] = arrays["body_pos_w"][:, root_index].copy()
    arrays["root_rot"] = arrays["body_quat_w"][:, root_index].copy()
    height_shift = adjusted_root[:, 2] - root[:, 2]
    arrays["floor_correction"] = (arrays.get("floor_correction", np.zeros(len(q))) + height_shift).astype(np.float32)
    feet_ids = [i for i, geom in enumerate(g.colliders) if geom["node"] in g.feet]
    arrays["min_foot_height"] = poses[2][:, feet_ids, 2].min(1).astype(np.float32)
    arrays["min_collision_height"] = after.astype(np.float32)
    # Retargeting IK errors concern the original source fit and are stale after repair.
    if "ik_position_error" in arrays:
        arrays["ground_repair_original_ik_position_error"] = arrays.pop("ik_position_error")
    arrays["ground_repair_version"] = np.array(1, dtype=np.int32)
    arrays["ground_repair_input_sha256"] = np.array(source_hash)
    arrays["ground_repair_method"] = np.array(method)
    arrays["ground_repair_root_height_delta"] = height_shift.astype(np.float32)
    arrays["ground_repair_joint_delta"] = (adjusted_q - q).astype(np.float32)
    arrays["ground_repair_position_delta"] = (body_pos - original[0][:, selected]).astype(np.float32)
    arrays["ground_repair_geometry_scope"] = np.array(
        "training USD versus z=0; no scene reconstruction or dynamic certification"
    )
    for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Nonfinite output {key}")
    temporary = destination.with_suffix(".npz.partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, destination)
    mean_contact, max_contact = contact_errors(g, original, poses)
    report.update(
        modified=True,
        method=method,
        output_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        after_min_clearance_m=float(after.min()),
        after_penetrating_frames=int((after < 0).sum()),
        interpolated_min_clearance_m=float(mid_clearance.min()),
        max_root_lift_m=float(height_shift.max()),
        max_joint_delta_deg=float(np.rad2deg(abs(adjusted_q - q)).max()),
        max_added_root_speed_m_s=float(abs(np.gradient(height_shift, 1 / fps)).max()),
        max_added_joint_speed_rad_s=float(abs(np.gradient(adjusted_q - q, 1 / fps, axis=0)).max()),
        mean_original_foot_contact_displacement_m=mean_contact,
        max_original_foot_contact_displacement_m=max_contact,
        solver_log=log,
        elapsed_s=time.monotonic() - started,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--pattern", default="*.npz")
    parser.add_argument("--resume", action="store_true", help="Reuse staged files only after verifying all hashes")
    args = parser.parse_args()
    paths = sorted(args.data.rglob(args.pattern))
    if not paths:
        parser.error("No motion files found")
    roots = [args.data.resolve(), args.output.resolve(), args.backup.resolve()]
    for i, first in enumerate(roots):
        for second in roots[i + 1 :]:
            if first.is_relative_to(second) or second.is_relative_to(first):
                parser.error("Input, output and backup must be separate, non-overlapping directories")
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = RepairGeometry()
    report_path = args.output / "repair_report.json"
    previous = (
        {r["file"]: r for r in json.loads(report_path.read_text())} if args.resume and report_path.exists() else {}
    )
    reports = []
    for path in paths:
        relative = path.relative_to(args.data)
        prior = previous.get(str(relative))
        if prior is not None:
            for file, expected in (
                (path, prior["input_sha256"]),
                (args.output / relative, prior["output_sha256"]),
                (args.backup / relative, prior["input_sha256"]),
            ):
                if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Resume hash differs: {file}")
            print(f"Verified staged result {relative}", flush=True)
            report = prior
        else:
            print(f"Repairing {relative}", flush=True)
            report = repair_file(path, args.output / relative, args.backup / relative, geometry)
        report["file"] = str(relative)
        reports.append(report)
        print(json.dumps({k: v for k, v in report.items() if k not in {"solver_log", "backup"}}), flush=True)
        (args.output / "repair_report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
