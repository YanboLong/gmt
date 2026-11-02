"""Shared terrain geometry and differentiable height queries for SuperMimic.

The physics mesh is authoritative. ``from_scene`` rasterizes that very mesh once;
it does not regenerate a second, approximately matching terrain. All query
coordinates and returned heights are relative to the selected tile's spawn
origin. A tile is shared by many environments and stored only once.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .geometry import heading, quat_inv, rotate, unit_quat


def stepped_tile_mesh(kind, size=(12.0, 12.0), step_width=0.5, step_height=0.04, platform_width=2.0, seed=0):
    """Generate flat treads and vertical risers, with a level central spawn area.

    The returned trimesh uses the Isaac Lab sub-terrain convention [0, size].
    ``stairs`` rises then descends in both x directions; ``inverted_pyramid``
    has a low central platform and increasingly high square rings. Random
    blocks use a private RNG, so geometry generation never changes training RNG.
    """
    import trimesh

    if kind not in {"flat", "random_steps", "stairs", "inverted_pyramid"}:
        raise ValueError(f"Unknown SuperMimic terrain kind: {kind}")
    if min(size) <= 0 or step_width <= 0 or step_height < 0 or platform_width <= 0:
        raise ValueError("Terrain dimensions must be positive and step_height nonnegative")
    nx, ny = (round(length / step_width) for length in size)
    if nx < 2 or ny < 2 or any(abs(n * step_width - length) > 1e-6 for n, length in zip((nx, ny), size, strict=True)):
        raise ValueError("Tile size must be an integer multiple of step_width")
    x = (np.arange(nx) + 0.5) * step_width - size[0] / 2
    y = (np.arange(ny) + 0.5) * step_width - size[1] / 2
    xx, yy = np.meshgrid(x, y, indexing="xy")
    if kind == "flat":
        heights = np.zeros((ny, nx))
    elif kind == "random_steps":
        heights = np.random.default_rng(seed).integers(0, 3, (ny, nx)) * (step_height / 2)
        heights[(abs(xx) < platform_width / 2) & (abs(yy) < platform_width / 2)] = 0.0
    else:
        distance = abs(xx) if kind == "stairs" else np.maximum(abs(xx), abs(yy))
        levels = np.maximum(np.floor((distance - platform_width / 2) / step_width) + 1, 0)
        if kind == "stairs":
            available = max(1, round((size[0] - platform_width) / (2 * step_width)))
            peak = max(1, available // 2)
            levels = np.maximum(np.minimum(levels, 2 * peak - levels), 0)
        heights = levels * step_height

    # Only exposed faces are generated. Internal walls and overlapping boxes
    # would create unnecessary broad-phase pairs in the Newton mesh collider.
    vertices, faces = [], []

    def quad(points):
        first = len(vertices)
        vertices.extend(points)
        faces.extend(((first, first + 1, first + 2), (first, first + 2, first + 3)))

    bottom = min(-0.5, float(heights.min()) - 0.2)
    for j in range(ny):
        for i in range(nx):
            x0, x1 = i * step_width, (i + 1) * step_width
            y0, y1 = j * step_width, (j + 1) * step_width
            z = heights[j, i]
            quad(((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)))
            left = heights[j, i - 1] if i else bottom
            right = heights[j, i + 1] if i + 1 < nx else bottom
            below = heights[j - 1, i] if j else bottom
            above = heights[j + 1, i] if j + 1 < ny else bottom
            if z > left:
                quad(((x0, y1, left), (x0, y0, left), (x0, y0, z), (x0, y1, z)))
            if z > right:
                quad(((x1, y0, right), (x1, y1, right), (x1, y1, z), (x1, y0, z)))
            if z > below:
                quad(((x0, y0, below), (x1, y0, below), (x1, y0, z), (x0, y0, z)))
            if z > above:
                quad(((x1, y1, above), (x0, y1, above), (x0, y1, z), (x1, y1, z)))
    quad(((0, size[1], bottom), (size[0], size[1], bottom), (size[0], 0, bottom), (0, 0, bottom)))
    mesh = trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)
    return mesh, np.array([size[0] / 2, size[1] / 2, 0.0])


class TerrainMap(nn.Module):
    """Tile-indexed bilinear height field with gradients through query positions.

    ``heights`` is [tiles, y, x], ``lower_xy`` is [2] or [tiles, 2], and
    ``resolution`` is the spacing between samples in metres. At vertical step
    edges interpolation smooths over one sample spacing; collision geometry
    remains a true vertical riser. Unknown / out-of-map queries are explicitly
    masked by ``scan`` rather than silently treated as observed ground.
    """

    def __init__(self, heights, lower_xy, resolution, origins=None):
        super().__init__()
        if heights.ndim != 3 or min(heights.shape[-2:]) < 2 or resolution <= 0:
            raise ValueError("Expected [tiles, y>=2, x>=2] heights and positive resolution")
        lower_xy = torch.as_tensor(lower_xy, device=heights.device, dtype=heights.dtype)
        lower_xy = torch.broadcast_to(lower_xy, (heights.shape[0], 2)).clone()
        self.register_buffer("heights", heights)
        self.register_buffer("lower_xy", lower_xy)
        self.register_buffer("origins", heights.new_zeros((heights.shape[0], 3)) if origins is None else origins)
        self.resolution = float(resolution)
        y, x = torch.meshgrid(
            torch.arange(15, device=heights.device, dtype=heights.dtype) * 0.1 - 0.7,
            torch.arange(21, device=heights.device, dtype=heights.dtype) * 0.1 - 0.5,
            indexing="ij",
        )
        self.register_buffer("scan_offsets", torch.stack((x, y, torch.zeros_like(x)), -1))

    @staticmethod
    def _indices(terrain_ids, xy):
        terrain_ids = torch.as_tensor(terrain_ids, device=xy.device, dtype=torch.long)
        while terrain_ids.ndim < xy.ndim - 1:
            terrain_ids = terrain_ids.unsqueeze(-1)
        return terrain_ids.expand(xy.shape[:-1])

    def sample_with_validity(self, xy, terrain_ids):
        """Return local heights and the geometric coverage mask for [...,2] xy."""
        ids = self._indices(terrain_ids, xy)
        coordinates = (xy - self.lower_xy[ids]) / self.resolution
        maximum = xy.new_tensor([self.heights.shape[2] - 1, self.heights.shape[1] - 1])
        valid = ((coordinates >= 0) & (coordinates <= maximum)).all(-1)
        clipped = torch.minimum(coordinates.clamp_min(0), maximum)
        lower = clipped.floor().long()
        ix, iy = lower.unbind(-1)
        jx, jy = (ix + 1).clamp_max(self.heights.shape[2] - 1), (iy + 1).clamp_max(self.heights.shape[1] - 1)
        wx, wy = (clipped - lower).unbind(-1)
        value = (
            self.heights[ids, iy, ix] * (1 - wx) * (1 - wy)
            + self.heights[ids, iy, jx] * wx * (1 - wy)
            + self.heights[ids, jy, ix] * (1 - wx) * wy
            + self.heights[ids, jy, jx] * wx * wy
        )
        return value, valid

    def sample(self, xy, terrain_ids):
        return self.sample_with_validity(xy, terrain_ids)[0]

    def outside_bounds(self, xy, terrain_ids, *, margin=0.5):
        """Boundary truncation shared by physical and imagined transitions.

        Positions are tile-local, including aligned *raw* reference root XY.
        A boundary point is outside, matching the environment's conservative
        margin. Coverage from ``sample_with_validity`` remains a different
        concept: scans may legitimately observe terrain within this margin.
        """
        extent = ((self.heights.shape[2] - 1) * self.resolution, (self.heights.shape[1] - 1) * self.resolution)
        if margin < 0 or 2 * margin >= min(extent):
            raise ValueError("Terrain boundary margin must leave a positive interior")
        ids = self._indices(terrain_ids, xy)
        lower = self.lower_xy[ids]
        return ((xy <= lower + margin) | (xy >= lower + xy.new_tensor(extent) - margin)).any(-1)

    def scan(self, root, terrain_ids):
        """Return [B,2,15,21]: root-to-ground distance and coverage mask.

        ``root`` is [B,>=7], position then xyzw orientation, in tile-local
        coordinates. Quaternion yaw transforms the scan, so imagined motion
        obtains terrain from its newly predicted location at every step.
        """
        points = rotate(heading(unit_quat(root[:, 3:7]))[:, None, None], self.scan_offsets)
        points = points + root[:, None, None, :3]
        height, valid = self.sample_with_validity(points[..., :2], terrain_ids)
        distance = root[:, None, None, 2] - height
        distance = torch.where(valid, distance, torch.zeros_like(distance))
        return torch.stack((distance, valid.to(distance.dtype)), 1)

    @classmethod
    def from_scene(cls, terrain, resolution=0.025, chunk_size=65536):
        """Compatibility bridge; new scene adapters call rasterize_scene directly."""
        from ..scene_terrain import rasterize_scene

        return rasterize_scene(cls, terrain, resolution, chunk_size)


def terrain_ids(terrain):
    """Map each environment to its shared tile; valid after terrain curriculum updates."""
    return terrain.terrain_levels * terrain.terrain_origins.shape[1] + terrain.terrain_types


def terrain_level_changes(fallen, completed, progress, episode_steps, *, min_progress=0.8, min_steps=25):
    """Return promote/demote flags for completed episodes, without scene mutation.

    ``completed`` is a normal time-out or clip end, and ``progress`` is actual
    displacement from that episode's spawn, in metres. A failure always demotes;
    surviving a tiny motion tail is insufficient evidence to promote. Apply the
    result before the next reset and record its new tile id in new transitions.
    """
    if min_progress <= 0 or min_steps < 1:
        raise ValueError("Terrain curriculum progress and episode duration must be positive")
    down = fallen.bool()
    up = completed.bool() & ~down & (progress >= min_progress) & (episode_steps >= min_steps)
    return up, down


@torch.no_grad()
def fuse_observed_maps(previous, previous_pose, previous_age, measured, pose, elapsed, max_age, map_cfg):
    """Reproject only previously seen cells, then overwrite with current depth.

    Maps contain ground height relative to their own anchor z and a known mask.
    Poses are xyz + yaw-only xyzw. No terrain truth enters this function.
    Nearest-cell historical splatting avoids inventing visibility at occlusions.
    """
    from .depth_camera import points_to_height_map

    batch, _, ny, nx = previous.shape
    xy = map_cfg.coordinates(device=previous.device, dtype=previous.dtype).reshape(1, -1, 2)
    points = torch.cat((xy.expand(batch, -1, -1), previous[:, 0].reshape(batch, -1, 1)), -1)
    points = rotate(previous_pose[:, None, 3:7], points) + previous_pose[:, None, :3]
    points = rotate(quat_inv(pose[:, None, 3:7]), points - pose[:, None, :3])
    age = previous_age + torch.as_tensor(elapsed, device=previous.device).reshape(-1, 1, 1)
    valid = (previous[:, 1] > 0.5) & (age <= max_age)
    history = points_to_height_map(points, valid.flatten(1), map_cfg)
    grid_x = ((points[..., 0] - map_cfg.x_min) / map_cfg.resolution).round().long()
    grid_y = ((points[..., 1] - map_cfg.y_min) / map_cfg.resolution).round().long()
    in_grid = (grid_x >= 0) & (grid_x < nx) & (grid_y >= 0) & (grid_y < ny) & valid.flatten(1)
    indices = (grid_y * nx + grid_x).clamp(0, nx * ny - 1)
    ages = torch.full((batch, ny * nx), float("inf"), device=previous.device, dtype=previous.dtype)
    ages.scatter_reduce_(
        1, indices, torch.where(in_grid, age.flatten(1), torch.full_like(age.flatten(1), float("inf"))), reduce="amin"
    )
    observed = measured[:, 1:2] > 0.5
    result = torch.where(observed, measured, history)
    new_age = torch.where(observed[:, 0], torch.zeros_like(previous_age), ages.view(batch, ny, nx))
    return result, new_age
