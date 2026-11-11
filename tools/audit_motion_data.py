"""CPU audit of A3U motions against the training USD collision shapes and z=0 floor.

All frames are inspected. This is a kinematic ground/support audit, not a
self-collision or actuator-feasibility test. NPZ height annotations are not used
to classify motions. No input motion is modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/rigid"
URDF = ASSET / "urdf/a3u_29dof.urdf"
USD = ASSET / "usd/a3u_29dof.usd"


@dataclass
class Criteria:
    ground_tolerance_m: float = 0.005
    airborne_clearance_m: float = 0.05
    airborne_min_s: float = 0.6
    ballistic_rms_m: float = 0.05
    strong_clearance_m: float = 0.10
    strong_airborne_min_s: float = 1.0
    contact_tolerance_m: float = 0.02
    balance_margin_m: float = 0.08
    static_speed_m_s: float = 0.15
    static_joint_speed_rad_s: float = 0.6
    static_min_s: float = 0.6
    gravity_m_s2: float = 9.81


def spans(mask, minimum=1):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
        if b - a >= minimum
    ]


def ballistic_error(z, fps, gravity=9.81):
    """Best z0 + v0*t - g*t²/2 fit; internal joint torques cannot support whole-body COM."""
    t = np.arange(len(z), dtype=np.float64) / fps
    design = np.stack((np.ones_like(t), t), -1)
    adjusted = z + 0.5 * gravity * t**2
    coefficients = np.linalg.lstsq(design, adjusted, rcond=None)[0]
    return float(np.sqrt(np.mean((adjusted - design @ coefficients) ** 2)))


class Geometry:
    def __init__(self, urdf=URDF, usd=USD):
        from pxr import Usd, UsdGeom, UsdPhysics

        self.urdf, self.usd = Path(urdf), Path(usd)
        tree = ET.parse(urdf).getroot()
        stage = Usd.Stage.Open(str(usd))
        cache = UsdGeom.XformCache()
        rigid = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.controlled_joints = {p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
        edges = {j.find("child").get("link"): j for j in tree.findall("joint")}
        links = {p.GetName() for p in rigid}
        for child in list(links):
            while child in edges:
                child = edges[child].find("parent").get("link")
                links.add(child)
        assert links - edges.keys() == {"pelvis_link"}
        self.nodes = ["pelvis_link"]
        self.joints = []
        while len(self.nodes) < len(links):
            before = len(self.nodes)
            for child, joint in edges.items():
                parent = joint.find("parent").get("link")
                if child not in links or child in self.nodes or parent not in self.nodes:
                    continue
                origin = joint.find("origin")
                xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
                axis = joint.find("axis")
                axis = np.fromstring(axis.get("xyz") if axis is not None else "1 0 0", sep=" ")
                axis /= np.linalg.norm(axis)
                self.joints.append(
                    (
                        self.nodes.index(parent),
                        joint.get("name"),
                        joint.get("type"),
                        xyz,
                        Rotation.from_euler("xyz", rpy).as_matrix(),
                        axis,
                    )
                )
                self.nodes.append(child)
            if len(self.nodes) == before:
                raise ValueError("Disconnected URDF")
        self.mass_nodes, self.masses, self.com = [], [], []
        for p in rigid:
            mass = UsdPhysics.MassAPI(p)
            self.mass_nodes.append(self.nodes.index(p.GetName()))
            self.masses.append(float(mass.GetMassAttr().Get()))
            self.com.append(list(mass.GetCenterOfMassAttr().Get()))
        self.masses, self.com = np.array(self.masses), np.array(self.com)
        self.colliders = []
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if (
                not p.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False
            ):
                continue
            body = p
            while not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
                if not body:
                    raise ValueError(f"Collider has no rigid body: {p.GetPath()}")
            local = np.array(cache.GetLocalToWorldTransform(p) * cache.GetLocalToWorldTransform(body).GetInverse())
            record = dict(body=body.GetName(), node=self.nodes.index(body.GetName()), path=str(p.GetPath()))
            if p.IsA(UsdGeom.Mesh):
                points = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                points = points @ local[:3, :3] + local[3, :3]
                # Projection extrema of the original mesh and convex hull are identical.
                points = np.unique(points, axis=0)
                if len(points) > 4 and np.linalg.matrix_rank(points - points[0]) == 3:
                    points = points[ConvexHull(points).vertices]
                record.update(kind="mesh", vertices=points)
            elif p.IsA(UsdGeom.Cube):
                half = float(UsdGeom.Cube(p).GetSizeAttr().Get()) / 2
                points = np.array(list(product((-half, half), repeat=3)), dtype=np.float64)
                record.update(kind="mesh", vertices=points @ local[:3, :3] + local[3, :3])
            elif p.IsA(UsdGeom.Sphere):
                if not np.allclose(local[:3, :3] @ local[:3, :3].T, np.eye(3), atol=1e-6):
                    raise ValueError("Scaled sphere needs explicit handling")
                record.update(
                    kind="sphere", center=local[3, :3], radius=float(UsdGeom.Sphere(p).GetRadiusAttr().Get())
                )
            elif p.IsA(UsdGeom.Cylinder):
                cylinder = UsdGeom.Cylinder(p)
                if not np.allclose(local[:3, :3] @ local[:3, :3].T, np.eye(3), atol=1e-6):
                    raise ValueError("Scaled cylinder needs explicit handling")
                record.update(
                    kind="cylinder",
                    center=local[3, :3],
                    axis=local["XYZ".index(str(cylinder.GetAxisAttr().Get())), :3],
                    radius=float(cylinder.GetRadiusAttr().Get()),
                    half_height=float(cylinder.GetHeightAttr().Get()) / 2,
                )
            else:
                raise ValueError(f"Unsupported collider: {p.GetPath()} {p.GetTypeName()}")
            self.colliders.append(record)

    def fk(self, q, names, root_pos, root_rot):
        n = len(q)
        pos = np.empty((n, len(self.nodes), 3))
        rot = np.empty((n, len(self.nodes), 3, 3))
        pos[:, 0], rot[:, 0] = root_pos, root_rot
        lookup = {name: i for i, name in enumerate(names)}
        for i, (parent, name, kind, xyz, origin, axis) in enumerate(self.joints, 1):
            pos[:, i] = pos[:, parent] + np.einsum("nij,j->ni", rot[:, parent], xyz)
            orientation = rot[:, parent] @ origin
            if kind in {"revolute", "continuous"} and name in lookup and name in self.controlled_joints:
                angle = q[:, lookup[name]]
                x, y, z = axis
                cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                c, s = np.cos(angle)[:, None, None], np.sin(angle)[:, None, None]
                orientation = orientation @ (c * np.eye(3) + (1 - c) * np.outer(axis, axis) + s * cross)
            elif kind not in {"fixed", "revolute", "continuous"}:
                raise ValueError(f"Unsupported joint: {kind}")
            rot[:, i] = orientation
        return pos, rot

    def measure(self, q, names, root_pos, root_rot, criteria):
        pos, rot = self.fk(q, names, root_pos, root_rot)
        n = len(q)
        heights = np.empty((n, len(self.colliders)))
        bounds_lo, bounds_hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
        for i, geom in enumerate(self.colliders):
            node = geom["node"]
            if geom["kind"] == "mesh":
                vertices = geom["vertices"]
                heights[:, i] = pos[:, node, 2] + np.min(rot[:, node, 2] @ vertices.T, axis=1)
                touch = np.flatnonzero(heights[:, i] <= criteria.contact_tolerance_m)
                for axis in range(2):
                    projections = rot[touch, node, axis] @ vertices.T
                    bounds_lo[touch, axis] = np.minimum(
                        bounds_lo[touch, axis], pos[touch, node, axis] + projections.min(1)
                    )
                    bounds_hi[touch, axis] = np.maximum(
                        bounds_hi[touch, axis], pos[touch, node, axis] + projections.max(1)
                    )
            else:
                center = pos[:, node] + np.einsum("nij,j->ni", rot[:, node], geom["center"])
                if geom["kind"] == "sphere":
                    extent = np.full_like(center, geom["radius"])
                else:
                    axis = np.einsum("nij,j->ni", rot[:, node], geom["axis"])
                    extent = geom["half_height"] * np.abs(axis) + geom["radius"] * np.sqrt(np.maximum(0, 1 - axis**2))
                heights[:, i] = center[:, 2] - extent[:, 2]
                touch = heights[:, i] <= criteria.contact_tolerance_m
                bounds_lo[touch] = np.minimum(bounds_lo[touch], (center - extent)[touch, :2])
                bounds_hi[touch] = np.maximum(bounds_hi[touch], (center + extent)[touch, :2])
        centers = pos[:, self.mass_nodes] + np.einsum("nbij,bj->nbi", rot[:, self.mass_nodes], self.com)
        com = np.einsum("nbi,b->ni", centers, self.masses) / self.masses.sum()
        gap = np.maximum(np.maximum(bounds_lo - com[:, :2], com[:, :2] - bounds_hi), 0)
        contact = np.isfinite(bounds_lo).all(1)
        gap[~contact] = 0
        return heights.min(1), heights.argmin(1), com, np.linalg.norm(gap, axis=1), contact


def classify(clearance, com, gap, contact, q, fps, criteria):
    segments = []
    for start, end in spans(clearance < -criteria.ground_tolerance_m):
        worst = start + int(clearance[start:end].argmin())
        segments.append(
            dict(
                kind="ground_penetration",
                start_frame=start,
                end_frame=end - 1,
                duration_s=(end - start) / fps,
                worst_frame=worst,
                max_depth_m=float(-clearance[worst]),
            )
        )
    for start, end in spans(clearance > criteria.airborne_clearance_m, math.ceil(criteria.airborne_min_s * fps) + 1):
        rms = ballistic_error(com[start:end, 2], fps, criteria.gravity_m_s2)
        if rms > criteria.ballistic_rms_m:
            strong = [
                (a, b)
                for a, b in spans(
                    clearance[start:end] > criteria.strong_clearance_m,
                    math.ceil(criteria.strong_airborne_min_s * fps) + 1,
                )
                if ballistic_error(com[start + a : start + b, 2], fps, criteria.gravity_m_s2) > criteria.ballistic_rms_m
            ]
            segments.append(
                dict(
                    kind="unsupported_nonballistic",
                    start_frame=start,
                    end_frame=end - 1,
                    duration_s=(end - start) / fps,
                    ballistic_rms_m=rms,
                    min_clearance_m=float(clearance[start:end].min()),
                    median_clearance_m=float(np.median(clearance[start:end])),
                    strong_evidence=bool(strong),
                    strong_seconds=sum((b - a) / fps for a, b in strong),
                )
            )
    speed = np.linalg.norm(np.gradient(com, 1 / fps, axis=0), axis=1)
    joint_speed = np.sqrt(np.mean(np.gradient(q, 1 / fps, axis=0) ** 2, axis=1))
    static = (
        contact
        & (clearance >= -criteria.ground_tolerance_m)
        & (gap > criteria.balance_margin_m)
        & (speed < criteria.static_speed_m_s)
        & (joint_speed < criteria.static_joint_speed_rad_s)
    )
    for start, end in spans(static, math.ceil(criteria.static_min_s * fps) + 1):
        segments.append(
            dict(
                kind="static_support_review",
                start_frame=start,
                end_frame=end - 1,
                duration_s=(end - start) / fps,
                max_com_outside_contact_aabb_m=float(gap[start:end].max()),
            )
        )
    return segments


_GEOMETRY = None


def worker_init():
    global _GEOMETRY
    _GEOMETRY = Geometry()


def audit_file(job):
    path, root, criteria = job
    relative = str(path.relative_to(root))
    try:
        stat_before = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as source:
            q = np.array(source["joint_pos"], dtype=np.float64)
            fps = float(source["fps"])
            names = [str(x) for x in source["joint_names"]]
            bodies = [str(x) for x in source["body_names"]]
            index = bodies.index("pelvis_link")
            root_pos = np.asarray(source["body_pos_w"][:, index], dtype=np.float64)
            quat = np.asarray(source["body_quat_w"][:, index], dtype=np.float64)
            orders = [str(source[k].item()).lower() for k in ("quaternion_order", "quat_order") if k in source]
            if not orders or len(set(orders)) != 1 or orders[0] not in {"wxyz", "xyzw"}:
                raise ValueError(f"Missing or ambiguous quaternion convention: {orders}")
            if orders[0] == "wxyz":
                quat = quat[:, [1, 2, 3, 0]]
            if q.ndim != 2 or q.shape[1] != len(names) or len(names) != len(set(names)) or len(q) < 2:
                raise ValueError("Invalid joint array or names")
            if root_pos.shape != (len(q), 3) or quat.shape != (len(q), 4) or not (0 < fps < 1000):
                raise ValueError("Invalid root shape or fps")
            if (
                any(not np.isfinite(v).all() for v in (q, root_pos, quat))
                or (np.linalg.norm(quat, axis=1) < 1e-6).any()
            ):
                raise ValueError("Nonfinite state or zero quaternion")
            extra = dict(
                source_review_required=bool(source["review_required"].item()) if "review_required" in source else None
            )
        assert _GEOMETRY is not None
        required = _GEOMETRY.controlled_joints
        # The training asset fixes the two head DOFs; motion-controlled chains must be complete.
        missing = required - set(names)
        if missing:
            raise ValueError(f"Missing controlled joints: {sorted(missing)}")
        results = []
        for start in range(0, len(q), 512):
            sl = slice(start, start + 512)
            results.append(
                _GEOMETRY.measure(q[sl], names, root_pos[sl], Rotation.from_quat(quat[sl]).as_matrix(), criteria)
            )
        clearance, closest, com, gap, contact = (np.concatenate(v) for v in zip(*results, strict=True))
        segments = classify(clearance, com, gap, contact, q, fps, criteria)
        for segment in segments:
            segment.update(file=relative, start_s=segment["start_frame"] / fps, end_s=segment["end_frame"] / fps)
            if segment["kind"] == "ground_penetration":
                segment["body"] = _GEOMETRY.colliders[closest[segment["worst_frame"]]]["body"]
                segment["collider"] = _GEOMETRY.colliders[closest[segment["worst_frame"]]]["path"]
        worst = int(clearance.argmin())
        kinds = Counter(s["kind"] for s in segments)
        penetration_frames = int((clearance < -criteria.ground_tolerance_m).sum())
        semantic = bool(
            re.search(
                r"(?:^|_)(?:sit|sitting|chair|bench|obstacles?\d*|ladder|stairs?|climb(?:ing|er)?|hang(?:ing)?|"
                r"crutch(?:es)?|edge|fence)(?:_|$)",
                path.stem,
                re.I,
            )
        )
        row = dict(
            file=relative,
            frames=len(q),
            fps=fps,
            duration_s=(len(q) - 1) / fps,
            ground_penetration=bool(penetration_frames),
            max_penetration_m=float(max(0, -clearance[worst])),
            penetration_frames=penetration_frames,
            penetration_fraction=penetration_frames / len(q),
            frames_below_2cm=int((clearance < -0.02).sum()),
            frames_below_5cm=int((clearance < -0.05).sum()),
            worst_frame=worst,
            worst_time_s=worst / fps,
            worst_body=_GEOMETRY.colliders[closest[worst]]["body"],
            support_required=bool(kinds["unsupported_nonballistic"]),
            support_seconds=sum(s["duration_s"] for s in segments if s["kind"] == "unsupported_nonballistic"),
            support_strong=any(s.get("strong_evidence", False) for s in segments),
            support_strong_seconds=sum(s.get("strong_seconds", 0) for s in segments),
            support_review=bool(kinds["static_support_review"]),
            support_review_seconds=sum(s["duration_s"] for s in segments if s["kind"] == "static_support_review"),
            scene_name_review=semantic,
            min_clearance_m=float(clearance.min()),
            max_clearance_m=float(clearance.max()),
            sha256=digest,
            **extra,
        )
        stat_after = path.stat()
        if (stat_before.st_size, stat_before.st_mtime_ns) != (stat_after.st_size, stat_after.st_mtime_ns):
            raise ValueError("Input changed during audit")
        return row, segments
    except Exception as error:
        return dict(file=relative, error=f"{type(error).__name__}: {error}"), []


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Pilot only; omitted for a complete audit")
    args = parser.parse_args()
    root, out = args.data.resolve(), args.output.resolve()
    paths = sorted(root.rglob("*.npz"))
    if args.limit:
        paths = paths[: args.limit]
    out.mkdir(parents=True, exist_ok=True)
    criteria = Criteria()
    started = time.monotonic()
    rows, segments = [], []
    with (
        ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as pool,
        (out / "progress.jsonl").open("w") as stream,
    ):
        for i, (row, parts) in enumerate(pool.map(audit_file, ((p, root, criteria) for p in paths)), 1):
            rows.append(row)
            segments.extend(parts)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if i % 100 == 0 or i == len(paths):
                print(f"Audited {i}/{len(paths)} files; elapsed {time.monotonic() - started:.1f}s", flush=True)
    good = [r for r in rows if "error" not in r]
    counts = {
        k: sum(bool(r[k]) for r in good)
        for k in ("ground_penetration", "support_required", "support_strong", "support_review", "scene_name_review")
    }
    counts.update(
        total_files=len(paths),
        audited_files=len(good),
        errors=len(rows) - len(good),
        total_frames=sum(r["frames"] for r in good),
        both_ground_and_support=sum(r["ground_penetration"] and r["support_required"] for r in good),
        penetration_over_2cm=sum(r["max_penetration_m"] > 0.02 for r in good),
        penetration_over_5cm=sum(r["max_penetration_m"] > 0.05 for r in good),
    )
    summary = dict(
        data_root=str(root),
        criteria=asdict(criteria),
        counts=counts,
        elapsed_s=time.monotonic() - started,
        full_scan=args.limit is None,
        audit_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),
        geometry={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (URDF, USD)
        },
        scope=(
            "All frames; USD collision vs z=0 plane; COM free-fall and conservative static support review; "
            "no self-collision or motor feasibility test."
        ),
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_csv(out / "all_motions.csv", rows)
    write_csv(out / "segments.csv", segments)
    for kind in counts.keys() & {
        "ground_penetration",
        "support_required",
        "support_strong",
        "support_review",
        "scene_name_review",
    }:
        selected = [r for r in good if r[kind]]
        write_csv(out / f"{kind}.csv", selected)
        (out / f"{kind}.txt").write_text("".join(r["file"] + "\n" for r in selected))
    write_csv(out / "errors.csv", [r for r in rows if "error" in r])
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    # Limit BLAS threads as well in the invoking environment when sharing a training host.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
