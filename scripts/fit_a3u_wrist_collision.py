#!/usr/bin/env python3
"""Fit local, collision-enabled convex wrist pieces from the legacy USD.

Only roll collision geometry is changed. Yaw, cameras and palms are obstacles,
not editable geometry. Output vertices are in each roll link's local frame.
The conservative pieces are intersections of original hulls and separating
halfspaces of the moving obstacles; their union preserves nonconvex detail.
Run in gmt_newton, then build_a3u_rigid_asset.py and collision/coverage checks.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import tempfile
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.stats import qmc
from pxr import Usd, UsdGeom, UsdPhysics
import build_a3u_rigid_asset as builder


def collision_meshes(stage, body_name):
    cache = UsdGeom.XformCache()
    result = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body or body.GetName() != body_name:
            continue
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        result.append((str(prim.GetPath()), ConvexHull(points)))
    return result


def inscribed_vertices(vertices, limit=64):
    """Keep a bounded vertex count without enlarging any safe convex piece."""
    vertices = vertices[ConvexHull(vertices).vertices]
    if len(vertices) <= limit:
        return vertices
    ids = [int(np.argmax(np.linalg.norm(vertices - vertices.mean(0), axis=1)))]
    distance = np.full(len(vertices), np.inf)
    for _ in range(limit - 1):
        distance = np.minimum(distance, np.sum((vertices - vertices[ids[-1]]) ** 2, axis=1))
        ids.append(int(np.argmax(distance)))
    return vertices[ids]


def inside(points, equations):
    return np.all(points @ equations[:, :3].T + equations[:, 3] <= 1e-10, axis=1)


def fit(source, model, grid, clearance, max_parts):
    stage = Usd.Stage.Open(str(source))
    data = mujoco.MjData(model)
    results = []
    rng = np.random.default_rng(765)
    for side in ('left', 'right'):
        roll = model.body(f'{side}_wrist_roll_Link').id
        yaw = model.body(f'{side}_wrist_yaw_Link').id
        original = collision_meshes(stage, f'{side}_wrist_roll_Link')
        obstacles = collision_meshes(stage, f'{side}_wrist_yaw_Link')
        joints = [model.joint(f'{side}_wrist_{axis}_joint').id for axis in ('pitch', 'yaw')]
        relevant = [[] for _ in original]
        for angles in itertools.product(*[np.linspace(*model.jnt_range[j], grid) for j in joints]):
            data.qpos[model.jnt_qposadr[joints]] = angles
            mujoco.mj_kinematics(model, data)
            rotation = data.xmat[yaw].reshape(3, 3).T @ data.xmat[roll].reshape(3, 3)
            translation = (data.xpos[yaw] - data.xpos[roll]) @ data.xmat[roll].reshape(3, 3)
            for _, obstacle in obstacles:
                normals = obstacle.equations[:, :3] @ rotation
                equations = np.c_[normals, obstacle.equations[:, 3] - normals @ translation]
                for index, (_, hull) in enumerate(original):
                    # A fully separating face means this obstacle is irrelevant
                    # even to the unmodified hull at this pose.
                    if np.max(np.min(hull.points[hull.vertices] @ normals.T + equations[:, 3], axis=0)) >= clearance:
                        continue
                    relevant[index].append(equations)
        for index, (path, hull) in enumerate(original):
            points = hull.points[hull.vertices]
            seeds = qmc.Halton(3, scramble=False).random(160) * np.ptp(points, axis=0) + points.min(0)
            seeds = np.vstack([points.mean(0), seeds])
            seeds = seeds[np.all(seeds @ hull.equations[:, :3].T + hull.equations[:, 3] < -clearance, axis=1)]
            samples = rng.uniform(points.min(0), points.max(0), (20000, 3))
            samples = samples[inside(samples, hull.equations)]
            candidates = []
            for seed in seeds:
                constraints = [hull.equations]
                for obstacle in relevant[index]:
                    distances = obstacle[:, :3] @ seed + obstacle[:, 3]
                    face = int(np.argmax(distances))
                    if distances[face] <= clearance + .0001:
                        break
                    plane = -obstacle[face].copy()
                    plane[3] += clearance
                    constraints.append(plane[None])
                else:
                    vertices = HalfspaceIntersection(np.concatenate(constraints), seed).intersections
                    vertices = inscribed_vertices(vertices)
                    candidate = ConvexHull(vertices)
                    candidates.append((vertices, inside(samples, candidate.equations)))
            if not candidates:
                raise ValueError(f'No safe local kernel for {path}')
            covered = np.zeros(len(samples), bool)
            pieces = []
            for _ in range(max_parts):
                vertices, coverage = max(candidates, key=lambda c: np.count_nonzero(c[1] & ~covered))
                if np.mean(coverage & ~covered) < .005:
                    break
                covered |= coverage
                pieces.append(vertices.tolist())
            result = dict(path=path, body=f'{side}_wrist_roll_Link', vertices=pieces,
                          original_volume_m3=hull.volume, estimated_retained_fraction=float(covered.mean()),
                          coverage_samples=len(samples), candidate_count=len(candidates))
            results.append(result)
            print(f'{side}/{index}: {len(pieces)} pieces, retained {covered.mean():.2%}', flush=True)
        data.qpos[:] = model.qpos0
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--grid', type=int, default=101)
    parser.add_argument('--clearance', type=float, default=.001)
    parser.add_argument('--max-parts', type=int, default=4)
    args = parser.parse_args()
    if args.grid < 3 or args.clearance <= 0 or args.max_parts < 1:
        parser.error('grid must be >=3; clearance and max-parts must be positive')
    source = builder.DEFAULT_ASSET / 'rigid/source/a3u_29dof_legacy.usd'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != builder.LEGACY_SHA256:
        raise ValueError('Unexpected source asset')
    with tempfile.TemporaryDirectory(prefix='a3u_wrist_fit_') as scratch:
        model = builder.export_mjcf(source, Path(scratch))
        result = fit(source, model, args.grid, args.clearance, args.max_parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(schema=1, source_sha256=digest, grid=args.grid,
        clearance_m=args.clearance, max_parts=args.max_parts, collision_meshes=result), indent=2) + '\n')


if __name__ == '__main__':
    main()
