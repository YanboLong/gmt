#!/usr/bin/env python3
"""Fit separate palm, thumb and finger convexes from the rigid USD visuals.

Fixed hand visual parts are grouped anatomically, never across the thumb web.
Every resulting piece is constrained inside the original hand convex hull, so
it cannot introduce new external contact space. This changes geometry only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
from pxr import Usd, UsdGeom, UsdPhysics
import build_a3u_rigid_asset as builder


def bounded_hull(points, limit=64):
    """Greedily refine an inscribed hull by its largest outside-plane error."""
    points = points[ConvexHull(points).vertices]
    if len(points) <= limit:
        return points
    ids = set(np.argmax(points @ np.r_[np.eye(3), -np.eye(3)].T, axis=0).tolist())
    while len(ids) < limit:
        vertices = points[sorted(ids)]
        equations = ConvexHull(vertices).equations
        error = np.max(points @ equations[:, :3].T + equations[:, 3], axis=1)
        index = int(np.argmax(error))
        if error[index] < 1e-10:
            break
        ids.add(index)
    return points[sorted(ids)]


def hand_parts(stage, side):
    cache = UsdGeom.XformCache()
    groups = {}
    original = None
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body or body.GetName() != f'{side}_wrist_yaw_Link':
            continue
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            if 'hand_convex' in str(prim.GetPath()):
                if original is not None:
                    raise ValueError('Expected one legacy hand hull per side')
                original = (str(prim.GetPath()), points)
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        name = prim.GetParent().GetName()
        if name.endswith('_palm'):
            group = 'palm'
        elif name.endswith('_thumb_roll') or name == 'thumb_abad':
            group = 'thumb_base'
        elif name in ('thumb_mcp', 'thumb_pip'):
            group = 'thumb_proximal'
        elif name == 'thumb_dip':
            group = 'thumb_tip'
        elif name.startswith('finger_'):
            suffix = name.rsplit('_', 1)[-1]
            group = 'finger_' + (suffix if suffix.isdigit() else '0')
        else:
            continue  # Yaw housing and camera remain untouched.
        groups.setdefault(group, []).append((str(prim.GetPath()), points))
    expected = {'palm', 'thumb_base', 'thumb_proximal', 'thumb_tip', *[f'finger_{i}' for i in range(4)]}
    if set(groups) != expected or original is None:
        raise ValueError(f'Unexpected hand visual structure: {side}: {groups.keys()}')
    return original, groups


def fit(source, padding=.0005):
    stage = Usd.Stage.Open(str(source))
    result = []
    for side in ('left', 'right'):
        (path, original), groups = hand_parts(stage, side)
        # Two overlapping palm sections keep the rounded casing accurately
        # covered under the runtime's 64-vertex convex limit.
        palm_meshes = groups.pop('palm')
        if len(palm_meshes) != 1:
            raise ValueError('Expected one palm visual mesh')
        palm_points = np.concatenate([p for _, p in palm_meshes])
        palm_mesh = UsdGeom.Mesh(stage.GetPrimAtPath(palm_meshes[0][0]))
        edges = []
        offset = 0
        indices = np.asarray(palm_mesh.GetFaceVertexIndicesAttr().Get())
        for count in palm_mesh.GetFaceVertexCountsAttr().Get():
            face = indices[offset:offset+count]; offset += count
            edges.extend(zip(face, np.roll(face, -1)))
        edge_points = palm_points[np.asarray(edges)]
        split = .5 * (palm_points[:, 0].min() + palm_points[:, 0].max())
        for label, cut, mask in (('palm_rear', split+.002, palm_points[:, 0] <= split + .002),
                                 ('palm_front', split-.002, palm_points[:, 0] >= split - .002)):
            crossing = (edge_points[:, 0, 0]-cut)*(edge_points[:, 1, 0]-cut) < 0
            segments = edge_points[crossing]
            ratio = (cut-segments[:, 0, 0])/(segments[:, 1, 0]-segments[:, 0, 0])
            intersections = segments[:, 0]+ratio[:, None]*(segments[:, 1]-segments[:, 0])
            groups[label] = [(palm_meshes[0][0], np.r_[palm_points[mask], intersections])]
        groups = {label: groups[label] for label in ('palm_rear', 'palm_front', 'thumb_base',
                  'thumb_proximal', 'thumb_tip', 'finger_0', 'finger_1', 'finger_2', 'finger_3')}
        original_hull = ConvexHull(original)
        pieces = []
        labels = []
        diagnostics = []
        for label, meshes in groups.items():
            points = np.concatenate([p for _, p in meshes])
            hull = ConvexHull(bounded_hull(points))
            planes = hull.equations.copy()
            planes[:, 3] -= padding
            planes = np.r_[planes, original_hull.equations]
            # The visual centroid is well inside both the part and old glove.
            center = hull.points[hull.vertices].mean(0)
            if np.max(planes[:, :3] @ center + planes[:, 3]) >= 0:
                raise ValueError(f'Invalid fitting interior: {side}/{label}')
            vertices = bounded_hull(HalfspaceIntersection(planes, center).intersections)
            if np.max(vertices @ original_hull.equations[:, :3].T + original_hull.equations[:, 3]) > 1e-9:
                raise ValueError('New hand collider extends outside original')
            eq = ConvexHull(vertices).equations
            errors = np.max(points @ eq[:, :3].T + eq[:, 3], axis=1)
            pieces.append(vertices.tolist()); labels.append(label)
            diagnostics.append(dict(part=label, visual_paths=[p for p, _ in meshes], vertices=len(vertices),
                visual_vertex_inside_fraction=float(np.mean(errors <= 1e-7)),
                visual_vertex_within_0_5mm_fraction=float(np.mean(errors <= .0005)),
                max_visual_vertex_plane_error_mm=float(errors.max()*1000)))
        result.append(dict(path=path, body=f'{side}_wrist_yaw_Link', vertices=pieces,
                           part_names=labels, diagnostics=diagnostics))
        for diagnostic in diagnostics:
            print(side, diagnostic['part'], 'vertices', diagnostic['vertices'],
                  'max vertex plane error mm', round(diagnostic['max_visual_vertex_plane_error_mm'], 4), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=builder.DEFAULT_ASSET / 'rigid/source/hand_collision.json')
    args = parser.parse_args()
    source = builder.DEFAULT_ASSET / 'rigid/source/a3u_29dof_legacy.usd'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != builder.LEGACY_SHA256:
        raise ValueError('Unexpected source asset')
    result = fit(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(schema=1, source_sha256=digest, padding_m=.0005,
                                         collision_meshes=result), indent=2) + '\n')


if __name__ == '__main__':
    main()
