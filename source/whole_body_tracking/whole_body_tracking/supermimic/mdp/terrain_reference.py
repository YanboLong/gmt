"""Kinematic terrain targets for flat-ground motion references.

This adapter is an online target generator, not a policy teacher. Its targets
use privileged terrain while the actor keeps the original reference command.
It solves low-step foot placement; IK residuals remain explicit because a
kinematic correction alone cannot guarantee dynamic feasibility or balance.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from itertools import product

import torch
import torch.nn.functional as F

from .geometry import heading, quat_exp, quat_inv, quat_log, quat_mul, rotate, unit_quat
from .kinematics import MJCF


def _foot_colliders(path):
    """Read the actual A3U MJCF foot spheres, in each ankle-roll link frame."""
    tree = ET.parse(path).getroot()
    positions, radii = [], []
    for side in ("left", "right"):
        body = tree.find(f".//body[@name='{side}_ankle_roll_Link']")
        if body is None:
            raise ValueError(f"Missing {side} ankle-roll link in {path}")
        geoms = [g for g in body.findall("geom") if g.get("name", "").startswith(f"{side}_foot")]
        if not geoms or any(g.get("type") != "sphere" for g in geoms):
            # Legacy rigid USD uses three convex sole meshes per foot.
            return _passive_foot_colliders(path)
        positions.append([[float(x) for x in g.get("pos", "0 0 0").split()] for g in geoms])
        radii.append([float(g.get("size").split()[0]) for g in geoms])
    if len(positions[0]) != len(positions[1]):
        raise ValueError("Both feet must have matching collision sample counts")
    return torch.tensor(positions), torch.tensor(radii)


def _passive_foot_colliders(path):
    """Sample rear sole, forefoot and toe at the reference's zero spring angles.

    Capsules are sampled along their whole axis; boxes use their corners. All
    samples are expressed in the ankle frame, which is the controlled IK target.
    Passive joints are never turned into extra IK controls.
    """
    import mujoco
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points, radii = [], []
    for side in ("left", "right"):
        ankle = model.body(f"{side}_ankle_roll_Link").id
        local_points, local_radii = [], []
        inverse = data.xmat[ankle].reshape(3, 3).T
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            body = int(model.geom_bodyid[geom])
            while body and body != ankle:
                body = int(model.body_parentid[body])
            if body != ankle:
                continue
            size, kind = model.geom_size[geom], model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                samples, radius = [np.zeros(3)], float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = np.linspace(-size[1], size[1], max(3, int(np.ceil(2 * size[1] / .02)) + 1))
                samples, radius = [np.array([0., 0., z]) for z in axis], float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                samples, radius = list(product(*[(-s, s) for s in size])), 0.0
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                samples, radius = model.mesh_vert[start:start + count], 0.0
            else:
                raise ValueError(f"Unsupported passive foot collider {model.geom(geom).name}: {kind}")
            rotation = data.geom_xmat[geom].reshape(3, 3)
            for sample in samples:
                point = data.geom_xpos[geom] + rotation @ np.asarray(sample)
                local_points.append(inverse @ (point - data.xpos[ankle]))
                local_radii.append(radius)
        if not local_points:
            raise ValueError(f"No passive foot colliders under {side} ankle")
        points.append(local_points)
        radii.append(local_radii)
    count = max(map(len, points))
    for p, r in zip(points, radii):
        padding = count - len(p)
        p.extend([p[-1]] * padding)
        r.extend([r[-1]] * padding)
    return torch.tensor(np.array(points), dtype=torch.float32), torch.tensor(radii)


def _smooth_time(value):
    """Fixed seven-frame triangular kernel; output interiors need three padding frames."""
    shape = value.shape
    flattened = value.movedim(1, -1).reshape(-1, 1, shape[1])
    weights = value.new_tensor([1, 2, 3, 4, 3, 2, 1]).view(1, 1, 7) / 16
    smoothed = F.conv1d(F.pad(flattened, (3, 3), mode="replicate"), weights)
    return smoothed.reshape(*shape[:1], *shape[2:], shape[1]).movedim(-1, 1)


def _velocity(value, dt):
    result = torch.empty_like(value)
    result[:, 1:-1] = (value[:, 2:] - value[:, :-2]) / (2 * dt)
    result[:, 0] = (value[:, 1] - value[:, 0]) / dt
    result[:, -1] = (value[:, -1] - value[:, -2]) / dt
    return result


class TerrainReferenceAdapter:
    """Generate terrain-feasible low-step targets while retaining motion style.

    ``align`` expresses raw reference poses in the reset root's XY/yaw frame;
    it preserves vertical coordinates. ``adapt`` returns corrected states and
    stores tensor diagnostics in ``last_metrics``. Pass four padding frames on
    each side and ``trim=4`` for boundary-independent smoothing and velocities.
    Ground truth is used only here and in privileged world-model/value inputs.
    """

    def __init__(self, math, terrain, *, iterations=12, chunk_size=512, damping=0.01, mjcf=None):
        if iterations < 1 or chunk_size < 1 or damping <= 0:
            raise ValueError("IK iterations, chunk size and damping must be positive")
        self.math, self.terrain = math, terrain
        self.iterations, self.chunk_size, self.damping = iterations, chunk_size, damping
        self.mjcf = Path(mjcf) if mjcf is not None else Path(
            getattr(math.kinematics, "mjcf_path", MJCF)
        )
        passive = math.layout.joints > math.layout.action_dim
        points, radius = (_passive_foot_colliders if passive else _foot_colliders)(self.mjcf)
        self.sphere_centers = points.to(math.default_q)
        self.sphere_radii = radius.to(math.default_q)
        self.kinematics = math.kinematics
        names = self.kinematics.joint_names
        self.leg_indices = [i for i, name in enumerate(names) if any(s in name for s in ("hip_", "knee_", "ankle_"))]
        if len(self.leg_indices) != 12:
            raise ValueError("The A3U terrain target adapter expects twelve controlled leg joints")
        tracked_names = self.kinematics.body_names
        self.foot_nodes = [
            self.kinematics.tracked[tracked_names.index(f"{side}_ankle_roll_Link")] for side in ("left", "right")
        ]
        needed = {0}
        ancestors = torch.zeros((2, 12), device=math.default_q.device)
        for foot, node in enumerate(self.foot_nodes):
            while node > 0:
                needed.add(node)
                joint = self.kinematics.joints[node]
                if joint in self.leg_indices:
                    ancestors[foot, self.leg_indices.index(joint)] = 1
                node = self.kinematics.parents[node]
        self.nodes = sorted(needed - {0})
        self.ancestors = ancestors
        self.last_metrics = {}

    @torch.no_grad()
    def align(self, reference, origin):
        if reference.ndim != 3 or origin.shape != (reference.shape[0], 7):
            raise ValueError("Expected reference [batch,time,state] and reset origin [batch,7]")
        result = reference.clone()
        _, _, root, _ = self.math.layout.unpack(result)
        inv_heading = quat_inv(heading(unit_quat(origin[:, 3:7])))[:, None]
        offset = torch.cat((origin[:, :2], torch.zeros_like(origin[:, 2:3])), -1)[:, None]
        root[..., :3] = rotate(inv_heading, root[..., :3] - offset)
        root[..., 3:7] = unit_quat(quat_mul(inv_heading, root[..., 3:7]))
        root[..., 7:10] = rotate(inv_heading, root[..., 7:10])
        root[..., 10:13] = rotate(inv_heading, root[..., 10:13])
        return result

    def _feet(self, root, q, *, jacobian=False):
        kin = self.kinematics
        positions, rotations = {0: root[..., :3]}, {0: unit_quat(root[..., 3:7])}
        joint_positions, joint_axes = {}, {}
        for node in self.nodes:
            parent, joint = kin.parents[node], kin.joints[node]
            positions[node] = positions[parent] + rotate(rotations[parent], kin.offset_pos[node])
            rotation = quat_mul(rotations[parent], kin.offset_quat[node])
            if joint >= 0:
                joint_positions[joint] = positions[node]
                joint_axes[joint] = rotate(rotation, kin.axes[node])
                rotation = quat_mul(rotation, quat_exp(kin.axes[node] * q[..., joint : joint + 1]))
            rotations[node] = rotation
        pos = torch.stack([positions[node] for node in self.foot_nodes], -2)
        rot = torch.stack([rotations[node] for node in self.foot_nodes], -2)
        if not jacobian:
            return pos, rot
        origins = torch.stack([joint_positions[joint] for joint in self.leg_indices], -2)
        axes = torch.stack([joint_axes[joint] for joint in self.leg_indices], -2)
        linear = torch.cross(axes.unsqueeze(-3), pos.unsqueeze(-2) - origins.unsqueeze(-3), dim=-1)
        linear = (linear * self.ancestors[..., None]).transpose(-1, -2)
        angular = (axes.unsqueeze(-3) * self.ancestors[..., None]).transpose(-1, -2)
        return pos, rot, linear, angular

    def _surface(self, foot_pos, foot_rot):
        """Conservative sphere-footprint samples with exact vertical sphere bottoms."""
        centers = foot_pos.unsqueeze(-2) + rotate(foot_rot.unsqueeze(-2), self.sphere_centers)
        bottom = centers.clone()
        bottom[..., 2] -= self.sphere_radii
        # Samples around each sphere also catch a nearby vertical step riser.
        offsets = bottom.new_tensor([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
        footprint = bottom.unsqueeze(-2) + self.sphere_radii[..., None, None] * offsets
        return footprint.flatten(-3, -2)

    def foot_surface(self, states):
        """Collision-derived reference foot samples [...,2,samples,3]."""
        q, _, root, _ = self.math.layout.unpack(states)
        return self._surface(*self._feet(root, q))

    def _solve(self, root, original_q, desired_pos, desired_rot):
        q = original_q.clone()
        eye = torch.eye(12, device=q.device, dtype=q.dtype)
        for _ in range(self.iterations):
            pos, rot, linear, angular = self._feet(root, q, jacobian=True)
            position_error = desired_pos - pos
            orientation_error = quat_log(quat_mul(desired_rot, quat_inv(unit_quat(rot))))
            # Metres and rotation radians are balanced by a 12 cm moment arm.
            jac = torch.cat((linear, 0.12 * angular), -2).flatten(-3, -2)
            error = torch.cat((position_error, 0.12 * orientation_error), -1).flatten(-2)
            transpose = jac.transpose(-1, -2)
            regularization = 2e-5
            matrix = transpose @ jac + (self.damping**2 + regularization) * eye
            right = (transpose @ error.unsqueeze(-1)).squeeze(-1)
            right -= regularization * (q[..., self.leg_indices] - original_q[..., self.leg_indices])
            delta = torch.linalg.solve(matrix, right)
            delta *= 0.15 / delta.abs().amax(-1, keepdim=True).clamp_min(0.15)
            q[..., self.leg_indices] = (q[..., self.leg_indices] + delta).clamp(
                self.math.lower[self.leg_indices], self.math.upper[self.leg_indices]
            )
        return q

    @torch.no_grad()
    def adapt(self, aligned_refs, terrain_ids, *, trim=1):
        if aligned_refs.ndim != 3 or aligned_refs.shape[1] < 3:
            raise ValueError("Terrain adaptation requires [batch,time>=3,state], including velocity padding")
        if trim < 0 or 2 * trim >= aligned_refs.shape[1]:
            raise ValueError("trim must leave at least one reference frame")
        result = aligned_refs.clone()
        original_q, original_dq, original_root, _ = self.math.layout.unpack(aligned_refs)
        q, dq, root, _ = self.math.layout.unpack(result)
        foot_pos, foot_rot, linear, _ = self._feet(original_root, original_q, jacobian=True)
        surface = self._surface(foot_pos, foot_rot)
        terrain_height, valid = self.terrain.sample_with_validity(surface[..., :2], terrain_ids)
        ground = terrain_height.amax(-1)
        cut = slice(trim, -trim if trim else None)
        if not torch.isfinite(terrain_height).all():
            raise ValueError("Terrain reference height queries must be finite")
        # Exact identity on zero-height terrain avoids unnecessary IK and retains
        # the original dataset's velocity convention and upper-body targets.
        flat = (ground == 0).flatten(1).all(-1)
        if flat.all():
            self.last_metrics = {
                "ik_position_residual_m": ground.new_zeros(()),
                "minimum_foot_clearance_m": surface[:, cut, ..., 2].amin(),
                "terrain_coverage": valid[:, cut].float().mean(),
                "root_offset_m": ground.new_zeros(()),
            }
            return result[:, cut]
        foot_velocity = original_root[..., None, 7:10] + torch.cross(
            original_root[..., None, 10:13], foot_pos - original_root[..., None, :3], dim=-1
        )
        foot_velocity += (linear @ original_dq[..., self.leg_indices, None].unsqueeze(-3)).squeeze(-1)
        sole_height = surface[..., 2].amin(-1)
        support = torch.softmax(-sole_height / 0.035 - foot_velocity.norm(dim=-1) / 0.4, -1)
        # The lower substantial support keeps a nearly extended other leg from
        # being stretched beyond its reach during double support. The fixed time
        # filter prevents root height jumps when a toe first reaches a new tread.
        support_ground = torch.where(support >= 0.15, ground, torch.inf).amin(-1)
        root_shift = _smooth_time(support_ground)
        root[..., 2] += root_shift
        # Anticipatory smoothing raises a swing foot before the step edge and
        # delays lowering until it clears that edge, never below the local tread.
        foot_shift = torch.maximum(ground, _smooth_time(ground))
        roughness = (ground - _smooth_time(ground)).abs().clamp_max(0.03) / 0.03
        swing = torch.sigmoid((sole_height - 0.04) / 0.015)
        foot_shift += 0.015 * roughness * swing
        desired_pos = foot_pos.clone()
        desired_pos[..., 2] += foot_shift
        flattened_q, flattened_root = q.flatten(0, 1), root.flatten(0, 1)
        desired = desired_pos.flatten(0, 1)
        desired_orientation = foot_rot.flatten(0, 1)
        for start in range(0, len(flattened_q), self.chunk_size):
            end = start + self.chunk_size
            flattened_q[start:end] = self._solve(
                flattened_root[start:end], flattened_q[start:end], desired[start:end], desired_orientation[start:end]
            )
        # Equal root/foot translations require no joint correction. Preserve the
        # source pose exactly instead of accepting numerical IK drift, including
        # flat frames in a longer window that reaches a step later on.
        unchanged_joints = (foot_shift == root_shift[..., None]).all(-1)
        q.copy_(torch.where(unchanged_joints[..., None], original_q, q))
        # Source velocities may have their own filtering/resampling convention.
        # Differentiate only the terrain correction: recomputing all velocities
        # made the same flat frame depend on whether its requested window also
        # included a distant step, and overwrote unchanged upper-body velocities.
        dq.copy_(original_dq + _velocity(q - original_q, self.math.dt))
        root[..., 7:10] = original_root[..., 7:10] + _velocity(root[..., :3] - original_root[..., :3], self.math.dt)
        # A batch can contain flat and stepped tiles. Preserve every flat motion's
        # original velocities and posture just as in the all-flat fast path.
        result[flat] = aligned_refs[flat]
        final_pos, final_rot = self._feet(root, q)
        final_surface = self._surface(final_pos, final_rot)
        final_height, final_valid = self.terrain.sample_with_validity(final_surface[..., :2], terrain_ids)
        self.last_metrics = {
            "ik_position_residual_m": (final_pos[:, cut] - desired_pos[:, cut]).norm(dim=-1).amax(),
            "minimum_foot_clearance_m": (final_surface[:, cut, ..., 2] - final_height[:, cut]).amin(),
            "terrain_coverage": final_valid[:, cut].float().mean(),
            "root_offset_m": root_shift[:, cut].abs().mean(),
        }
        if not torch.isfinite(result).all():
            raise RuntimeError("Terrain reference IK produced a non-finite state")
        return result[:, cut]
