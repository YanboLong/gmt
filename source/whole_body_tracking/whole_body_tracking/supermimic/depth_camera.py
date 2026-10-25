"""A3U D415 pinhole geometry, independent of Isaac Lab and rendering backends.

Depth is rectified optical-axis Z in metres, not distance along a unit ray.
Quaternions are xyzw throughout. Optical axes are right/down/forward; robot
axes are forward/left/up. Maps use row=y, column=x and contain height relative
to the map origin plus an explicit observed-cell mask.

The mount comes from A3U's bundled URDF, D415_in_torso_joint. It is a CAD
mounting transform, not an individual robot's calibrated optical extrinsic.
Nominal HD D415 FOV is 65 x 40 degrees. Override the intrinsics and optical
offset with the device calibration before claiming physical camera parity.
"""

import math
from dataclasses import dataclass

import torch

from .geometry import quat_inv, quat_mul, rotate, unit_quat

A3U_CAMERA_OVERVIEW_URL = "https://open.agibot.com/docs/aimdk/a3-ultra/v3_2/dev_guide/01-a3_overview"
A3U_CAMERA_TOPICS_URL = "https://open.agibot.com/docs/aimdk/a3-ultra/v3_2/dev_guide/07-06-sensor_data"
D415_SPECIFICATION_URL = "https://www.realsenseai.com/product-family/d415-family/"
A3U_CAMERA_URDF_URL = (
    "https://github.com/AgibotTech/A3-A3U-robot-model/blob/main/a3_ultra_t3d0/urdf/a3u_t3d0_collision_opt.urdf"
)


def _rpy_quaternion(rpy):
    r, p, y = (angle / 2 for angle in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


@dataclass(frozen=True)
class DepthCameraCfg:
    """Rectified D415 simulation profile with explicit calibration provenance.

    64x36 is a resize of the HD 16:9 field of view, not a native D415 stream.
    ``fx, fy, cx, cy`` are pixels at this output resolution and use the
    RealSense convention: the first pixel centre has coordinates (0, 0).
    Supply all four together to override the nominal FOV-derived intrinsics.
    """

    width: int = 64
    height: int = 36
    horizontal_fov_deg: float = 65.0
    vertical_fov_deg: float = 40.0
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    min_depth: float = 0.45
    max_depth: float = 4.0
    parent_body: str = "torso_Link"
    mount_position: tuple[float, float, float] = (0.124480946106383, 0.0, -0.0322504622882431)
    mount_rpy: tuple[float, float, float] = (0.0, 1.13446401379144, 0.0)
    # The URDF has no separate optical frame. Zero translation is the explicit
    # nominal approximation; do not infer a factory calibration from it.
    optical_position_in_mount: tuple[float, float, float] = (0.0, 0.0, 0.0)
    optical_quaternion_in_mount: tuple[float, float, float, float] = (-0.5, 0.5, -0.5, 0.5)
    calibration_provenance: str = "A3U URDF CAD mount; nominal D415 HD intrinsics; optical translation uncalibrated"

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Camera width and height must be positive")
        if not 0 < self.min_depth < self.max_depth or not math.isfinite(self.max_depth):
            raise ValueError("Camera depth interval must be finite and positive")
        if not 0 < self.horizontal_fov_deg < 180 or not 0 < self.vertical_fov_deg < 180:
            raise ValueError("Camera FOV must lie between 0 and 180 degrees")
        intrinsics = (self.fx, self.fy, self.cx, self.cy)
        if any(value is not None for value in intrinsics):
            if not all(value is not None and math.isfinite(value) for value in intrinsics):
                raise ValueError("Supply all of fx, fy, cx, cy as finite pixel values")
            if self.fx <= 0 or self.fy <= 0:
                raise ValueError("Camera focal lengths must be positive")
        pose = (
            *self.mount_position,
            *self.mount_rpy,
            *self.optical_position_in_mount,
            *self.optical_quaternion_in_mount,
        )
        if not all(math.isfinite(value) for value in pose):
            raise ValueError("Camera extrinsics must be finite")
        if not math.isclose(sum(value * value for value in self.optical_quaternion_in_mount), 1.0, abs_tol=1e-6):
            raise ValueError("Optical quaternion must have unit norm")

    @property
    def mount_quaternion(self) -> tuple[float, float, float, float]:
        return _rpy_quaternion(self.mount_rpy)

    @property
    def optical_position(self) -> tuple[float, float, float]:
        """Nominal optical position relative to torso_Link, for sensor config."""
        position, _ = camera_pose(
            torch.zeros(3, dtype=torch.float64), torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64), self
        )
        return tuple(position.tolist())

    @property
    def optical_quaternion(self) -> tuple[float, float, float, float]:
        """Optical-to-torso xyzw rotation, for an Isaac ``convention='ros'`` offset."""
        _, quaternion = camera_pose(
            torch.zeros(3, dtype=torch.float64), torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64), self
        )
        return tuple(quaternion.tolist())

    def intrinsics(self) -> tuple[float, float, float, float]:
        if self.fx is not None:
            return self.fx, self.fy, self.cx, self.cy
        return (
            self.width / (2 * math.tan(math.radians(self.horizontal_fov_deg) / 2)),
            self.height / (2 * math.tan(math.radians(self.vertical_fov_deg) / 2)),
            (self.width - 1) / 2,
            (self.height - 1) / 2,
        )

    def intrinsic_matrix(self, *, pixel_centres_at_half: bool = False) -> tuple[float, ...]:
        """Row-major K; Isaac Lab's ray pattern requires half-pixel centres."""
        fx, fy, cx, cy = self.intrinsics()
        shift = 0.5 if pixel_centres_at_half else 0.0
        return (fx, 0.0, cx + shift, 0.0, fy, cy + shift, 0.0, 0.0, 1.0)

    def isaac_intrinsic_matrix(self) -> tuple[float, ...]:
        return self.intrinsic_matrix(pixel_centres_at_half=True)


@dataclass(frozen=True)
class LocalMapCfg:
    """Metric cell centres; defaults give (Ny, Nx) = (15, 21)."""

    x_min: float = -0.5
    x_max: float = 1.5
    y_min: float = -0.7
    y_max: float = 0.7
    resolution: float = 0.1

    def __post_init__(self):
        if not all(math.isfinite(value) for value in (self.x_min, self.x_max, self.y_min, self.y_max, self.resolution)):
            raise ValueError("Map extents must be finite")
        if self.resolution <= 0 or self.x_max < self.x_min or self.y_max < self.y_min:
            raise ValueError("Map resolution must be positive and extents ordered")
        for span in (self.x_max - self.x_min, self.y_max - self.y_min):
            if not math.isclose(span / self.resolution, round(span / self.resolution), abs_tol=1e-6):
                raise ValueError("Map centre extents must be multiples of the resolution")

    @property
    def nx(self) -> int:
        return round((self.x_max - self.x_min) / self.resolution) + 1

    @property
    def ny(self) -> int:
        return round((self.y_max - self.y_min) / self.resolution) + 1

    def coordinates(self, *, device=None, dtype=torch.float32) -> torch.Tensor:
        """Return (Ny, Nx, 2), with x in the last-axis first component."""
        x = torch.linspace(self.x_min, self.x_max, self.nx, device=device, dtype=dtype)
        y = torch.linspace(self.y_min, self.y_max, self.ny, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((xx, yy), dim=-1)


def optical_rays(cfg: DepthCameraCfg, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Return (H, W, 3) unnormalised rays with z=1, suitable for Z depth."""
    fx, fy, cx, cy = cfg.intrinsics()
    v, u = torch.meshgrid(
        torch.arange(cfg.height, device=device, dtype=dtype),
        torch.arange(cfg.width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack(((u - cx) / fx, (v - cy) / fy, torch.ones_like(u)), -1)


def camera_pose(parent_position: torch.Tensor, parent_quaternion: torch.Tensor, cfg: DepthCameraCfg):
    """Compose torso pose and mount; return world optical position and xyzw."""
    parent_quaternion = unit_quat(parent_quaternion)
    mount_quaternion = parent_position.new_tensor(cfg.mount_quaternion)
    optical_offset = parent_position.new_tensor(cfg.optical_position_in_mount)
    mount_offset = parent_position.new_tensor(cfg.mount_position) + rotate(mount_quaternion, optical_offset)
    position = parent_position + rotate(parent_quaternion, mount_offset)
    quaternion = quat_mul(
        quat_mul(parent_quaternion, mount_quaternion), parent_position.new_tensor(cfg.optical_quaternion_in_mount)
    )
    return position, unit_quat(quaternion)


def ray_distance_to_z(distance: torch.Tensor, cfg: DepthCameraCfg) -> torch.Tensor:
    """Convert ray length in metres to optical Z; misses remain invalid."""
    rays = optical_rays(cfg, device=distance.device, dtype=distance.dtype)
    return distance / rays.norm(dim=-1)


def deproject_depth(depth_z: torch.Tensor, cfg: DepthCameraCfg):
    """Return optical points (B,H,W,3) and validity (B,H,W).

    Invalid points are zeroed but must still be filtered by the validity mask.
    Rectified D415 Z16 input must first be multiplied by its depth-unit scale.
    """
    if depth_z.ndim != 3 or depth_z.shape[-2:] != (cfg.height, cfg.width):
        raise ValueError(f"Expected depth (B,{cfg.height},{cfg.width}), got {tuple(depth_z.shape)}")
    if not depth_z.is_floating_point():
        raise ValueError("Depth must be floating-point optical Z in metres")
    valid = torch.isfinite(depth_z) & (depth_z >= cfg.min_depth) & (depth_z <= cfg.max_depth)
    depth = torch.where(valid, depth_z, torch.zeros_like(depth_z))
    rays = optical_rays(cfg, device=depth.device, dtype=depth.dtype)
    return depth.unsqueeze(-1) * rays, valid


def points_to_height_map(points_map: torch.Tensor, valid: torch.Tensor, cfg: LocalMapCfg) -> torch.Tensor:
    """Splat observed map-frame points to (B,2,Ny,Nx): top height and known.

    Uses the maximum observed height in each cell. Missing cells are height=0,
    known=0, so they cannot be confused with an observed zero-height surface.
    It performs no interpolation or filling of unseen regions.
    """
    if points_map.ndim < 3 or points_map.shape[-1] != 3 or points_map.shape[:-1] != valid.shape:
        raise ValueError("Point and validity shapes must be (B,...,3) and (B,...)")
    batch = points_map.shape[0]
    points = points_map.reshape(batch, -1, 3)
    finite = torch.isfinite(points).all(-1)
    points = torch.where(finite.unsqueeze(-1), points, torch.zeros_like(points))
    ix = torch.floor((points[..., 0] - cfg.x_min) / cfg.resolution + 0.5).long()
    iy = torch.floor((points[..., 1] - cfg.y_min) / cfg.resolution + 0.5).long()
    inside = valid.reshape(batch, -1).bool() & finite & (ix >= 0) & (ix < cfg.nx) & (iy >= 0) & (iy < cfg.ny)
    index = (iy * cfg.nx + ix).clamp(0, cfg.nx * cfg.ny - 1)
    z = torch.where(inside, points[..., 2], -torch.inf)
    heights = points.new_full((batch, cfg.nx * cfg.ny), -torch.inf)
    heights = heights.scatter_reduce(1, index, z, reduce="amax", include_self=True)
    known = torch.isfinite(heights)
    heights = torch.where(known, heights, torch.zeros_like(heights))
    return torch.stack((heights, known.to(heights.dtype)), dim=1).reshape(batch, 2, cfg.ny, cfg.nx)


def project_depth_to_map(
    depth_z: torch.Tensor,
    camera_position: torch.Tensor,
    camera_quaternion: torch.Tensor,
    map_position: torch.Tensor,
    map_quaternion: torch.Tensor,
    camera_cfg: DepthCameraCfg,
    map_cfg: LocalMapCfg,
) -> torch.Tensor:
    """Back-project optical Z and splat to an observed map (B,2,Ny,Nx).

    Camera pose is the world optical pose. Map rotation is a world heading
    (yaw only) quaternion, making map z equal world z minus map_position.z.
    A snapshot map remains anchored at this pose throughout imagination.
    """
    points, valid = deproject_depth(depth_z, camera_cfg)
    points_world = camera_position[:, None, None] + rotate(camera_quaternion[:, None, None], points)
    points_map = rotate(quat_inv(map_quaternion)[:, None, None], points_world - map_position[:, None, None])
    return points_to_height_map(points_map, valid, map_cfg)
