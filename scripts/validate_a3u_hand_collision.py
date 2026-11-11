#!/usr/bin/env python3
"""Measure rigid hand coverage and render actual USD collision/visual overlays.

Run after build_a3u_rigid_asset.py. Sampling is deterministic; coverage distance
is Euclidean point-to-triangle distance to the union of convex collision pieces.
Does not modify any asset. Dense articulated scans are separate from this test.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from trimesh.triangles import closest_point
from pxr import Usd, UsdGeom
import fit_a3u_hand_collision as fitting


def inside(points, hulls):
    covered = np.zeros(len(points), bool)
    for hull in hulls:
        eq = hull.equations
        for ids in np.array_split(np.flatnonzero(~covered), max(1, len(points)//4000)):
            covered[ids] |= np.all(points[ids] @ eq[:, :3].T + eq[:, 3] <= 1e-9, axis=1)
    return covered


def distance_to_union(points, hulls):
    distance = np.zeros(len(points))
    outside = np.flatnonzero(~inside(points, hulls))
    distance[outside] = np.inf
    for hull in hulls:
        eq = hull.equations
        bounds = np.max(points[outside] @ eq[:, :3].T + eq[:, 3], axis=1)
        candidates = outside[bounds < distance[outside]]
        triangles = hull.points[hull.simplices]
        for ids in np.array_split(candidates, max(1, len(candidates)//64)):
            if not len(ids):
                continue
            n, t = len(ids), len(triangles)
            p = np.repeat(points[ids], t, axis=0)
            projected = closest_point(np.tile(triangles, (n, 1, 1)), p)
            minimum = np.linalg.norm(projected-p, axis=1).reshape(n, t).min(axis=1)
            distance[ids] = np.minimum(distance[ids], minimum)
    return distance


def visual_triangles(stage, paths, body):
    cache = UsdGeom.XformCache()
    triangles = []
    for path in sorted(set(paths)):
        prim = stage.GetPrimAtPath(path)
        mesh = UsdGeom.Mesh(prim)
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
        vertices = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        offset = 0
        for count in counts:
            face = indices[offset:offset+count]; offset += count
            for i in range(1, count-1):
                triangles.append(vertices[[face[0], face[i], face[i+1]]])
    return np.asarray(triangles)


def analyze(asset, output):
    source = Usd.Stage.Open(str(asset/'rigid/source/a3u_29dof_legacy.usd'))
    current = Usd.Stage.Open(str(asset/'rigid/usd/a3u_29dof.usd'))
    recipe = json.loads((asset/'rigid/source/hand_collision.json').read_text())
    cache = UsdGeom.XformCache()
    rng = np.random.default_rng(20261111)
    reports = []; drawings = []
    for side, entry in zip(('left', 'right'), recipe['collision_meshes'], strict=True):
        (path, old_points), groups = fitting.hand_parts(source, side)
        assert path == entry['path']
        body = current.GetPrimAtPath(path).GetParent().GetParent()
        pieces = []
        for i in range(len(entry['vertices'])):
            p = path if i == 0 else path + f'_clearance_{i}'
            prim = current.GetPrimAtPath(p)
            transform = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
            vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
            pieces.append(ConvexHull(vertices))
        original = ConvexHull(old_points)
        assert max(np.max(h.points @ original.equations[:, :3].T + original.equations[:, 3]) for h in pieces) < 2e-7
        paths = [p for meshes in groups.values() for p, _ in meshes]
        triangles = visual_triangles(source, paths, source.GetPrimAtPath(path).GetParent().GetParent())
        areas = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)/2
        tri = triangles[rng.choice(len(triangles), 50000, p=areas/areas.sum())]
        uv = rng.random((len(tri), 2)); uv[uv.sum(1)>1] = 1-uv[uv.sum(1)>1]
        samples = tri[:, 0] + uv[:, :1]*(tri[:, 1]-tri[:, 0]) + uv[:, 1:]*(tri[:, 2]-tri[:, 0])
        distance = distance_to_union(samples, pieces)
        draws = rng.uniform(old_points.min(0), old_points.max(0), (150000, 3))
        volume_samples = draws[inside(draws, [original])]
        retained = inside(volume_samples, pieces).mean()
        # Central thumb web probe volume, all in the yaw body frame.
        web = rng.uniform([.145, -.01, .065], [.18, .01, .09], (10000, 3))
        web = web[inside(web, [original])]
        filled = inside(web, pieces).mean()
        result = dict(side=side, parts=len(pieces), surface_sample_count=len(samples),
            visual_surface_inside_fraction=float(np.mean(distance<=1e-9)),
            visual_surface_within_0_5mm_fraction=float(np.mean(distance<=.0005)),
            max_visual_surface_distance_mm=float(distance.max()*1000),
            p99_visual_surface_distance_mm=float(np.percentile(distance, 99)*1000),
            volume_sample_count=len(volume_samples), original_hand_volume_retained_fraction=float(retained),
            thumb_web_probe_count=len(web), thumb_web_probe_filled_fraction=float(filled),
            thumb_web_probe_bounds_m=[[.145, -.01, .065], [.18, .01, .09]])
        assert result['visual_surface_within_0_5mm_fraction'] > .995, result
        assert result['max_visual_surface_distance_mm'] < 1.0, result
        assert filled == 0, result
        reports.append(result); drawings.append((side, original, pieces, samples))
        print(json.dumps(result), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output/'hand_coverage.json').write_text(json.dumps(reports, indent=2)+'\n')
    render(drawings, output/'hand_comparison.png')
    return reports


def render(drawings, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Patch
    fig, axes = plt.subplots(2, 3, figsize=(13, 10))
    colors = ['#2076ac', '#3592bf', '#e59121', '#edab43', '#f2c76c', '#55a47d', '#55a47d', '#55a47d', '#55a47d']
    for row, (side, old, pieces, samples) in enumerate(drawings):
        for col, (hulls, dims, title) in enumerate([([old], (0,2), 'Before: one hand hull'),
                (pieces, (0,2), 'After: open thumb web'), (pieces, (0,1), 'After: separate fingers (XY)')]):
            ax = axes[row, col]; i,j = dims
            ax.scatter(samples[:,i]*1000, samples[:,j]*1000, c='#273845', s=.1, alpha=.3, rasterized=True)
            for index,hull in enumerate(hulls):
                p = hull.points[:,[i,j]]*1000; edge = ConvexHull(p)
                color = '#c66036' if col==0 else colors[index]
                ax.add_patch(Polygon(p[edge.vertices], facecolor=color, edgecolor=color, alpha=.32, linewidth=.8))
            ax.set_aspect('equal'); ax.autoscale(); ax.grid(alpha=.2)
            ax.set_xlabel('XYZ'[i]+' (mm)'); ax.set_ylabel('XYZ'[j]+' (mm)'); ax.set_title(side.title()+' / '+title)
            if col<2: ax.set_xlim(40,245); ax.set_ylim(-55,145)
    fig.suptitle('Rigid A3U hands: actual USD geometry before / after\nDark points: sampled visual mesh surface; translucent polygons: convex collision projections', fontsize=14)
    fig.legend(handles=[Patch(color='#2076ac',label='Palm (2 pieces)'),Patch(color='#e59121',label='Thumb (3 pieces)'),Patch(color='#55a47d',label='Other fingers (4 pieces)')],loc='lower center',ncol=3)
    fig.subplots_adjust(left=.06, right=.98, bottom=.10, top=.86, hspace=.35, wspace=.30)
    fig.savefig(output,dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=fitting.builder.DEFAULT_ASSET/'metadata')
    args=parser.parse_args()
    analyze(fitting.builder.DEFAULT_ASSET,args.output_dir)


if __name__=='__main__':main()
