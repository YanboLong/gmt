"""Query a camera map from imagined poses without revealing unobserved terrain."""

import torch

from .depth_camera import LocalMapCfg
from .geometry import heading, quat_inv, rotate, unit_quat

MIN_QUERY_COVERAGE = 1.0 / 16.0


def _bilinear_sample(values, grid):
    """Zero-padded align_corners=True bilinear sampling using portable gathers.

    Equivalent to grid_sample, including gradients with respect to coordinates
    and values, while avoiding its backend-specific ONNX/RKNN operator.
    """
    batch, channels, height, width = values.shape
    x = (grid[..., 0] + 1) * ((width - 1) / 2)
    y = (grid[..., 1] + 1) * ((height - 1) / 2)
    x0, y0 = torch.floor(x), torch.floor(y)
    dx, dy = x - x0, y - y0
    result = torch.zeros_like(values)
    flat = values.flatten(2)
    for ox, oy, weight in (
        (0, 0, (1 - dx) * (1 - dy)),
        (1, 0, dx * (1 - dy)),
        (0, 1, (1 - dx) * dy),
        (1, 1, dx * dy),
    ):
        ix, iy = x0 + ox, y0 + oy
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        index = (iy.clamp(0, height - 1) * width + ix.clamp(0, width - 1)).long()
        index = index.flatten(1).unsqueeze(1).expand(batch, channels, -1)
        neighbour = torch.gather(flat, 2, index).reshape_as(values)
        result = result + neighbour * (weight * valid).unsqueeze(1)
    return result


def query_depth_map(observed_map, map_pose, query_root, cfg=None, *, query_is_heading=False):
    """Return [B,2,Ny,Nx] confidence-gated distances and observed confidence.

    The snapshot map is fixed in its capture heading frame; query_root moves
    through that frame during imagination. No future camera or GT heights enter
    this function. Unknown cells and queries outside the map remain unknown.
    Below MIN_QUERY_COVERAGE, the distance feature is continuously attenuated
    by coverage/MIN_QUERY_COVERAGE, instead of amplifying near-zero evidence.
    Set query_is_heading only for an already heading-only query quaternion;
    this avoids redundant trigonometry in the exported deployment graph.
    """
    cfg = cfg or LocalMapCfg()
    xy = cfg.coordinates(device=query_root.device, dtype=query_root.dtype)
    offsets = torch.cat((xy, torch.zeros_like(xy[..., :1])), -1)
    rotation = unit_quat(query_root[:, 3:7])
    if not query_is_heading:
        rotation = heading(rotation)
    points = query_root[:, None, None, :3] + rotate(rotation[:, None, None], offsets)
    local = rotate(quat_inv(unit_quat(map_pose[:, 3:7]))[:, None, None], points - map_pose[:, None, None, :3])
    grid = torch.stack(
        (
            2 * (local[..., 0] - cfg.x_min) / (cfg.x_max - cfg.x_min) - 1,
            2 * (local[..., 1] - cfg.y_min) / (cfg.y_max - cfg.y_min) - 1,
        ),
        -1,
    )
    known = observed_map[:, 1:2].clamp(0, 1)
    weighted = torch.cat((observed_map[:, :1] * known, known), 1)
    sampled = _bilinear_sample(weighted, grid)
    coverage = sampled[:, 1:2].clamp(0, 1)
    # Normalise sufficiently observed cells; taper tiny-confidence boundaries
    # continuously to zero. Dividing by ~zero coverage previously amplified a
    # 0.0025-vs-zero FP16 coverage difference into a whole metre of height. The
    # same differentiable feature convention is used in training and export.
    relative_z = query_root[:, 2, None, None, None] - map_pose[:, 2, None, None, None]
    distance = (relative_z * coverage - sampled[:, :1]) / coverage.clamp_min(MIN_QUERY_COVERAGE)
    distance = torch.where(coverage > 0, distance, 0.0)
    return torch.cat((distance, coverage), 1)
