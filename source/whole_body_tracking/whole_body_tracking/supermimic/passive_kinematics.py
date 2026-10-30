"""Differentiable FK and conservative collision support for the passive-foot A3U.

The tree and mass properties come from the same bundled MJCF as the simulation
USD, including all four passive joints. MuJoCo is used only to read the model;
all runtime kinematics, rewards and world-model gradients stay in torch.
"""

import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .geometry import quat_exp, quat_mul, rotate, unit_quat
from .kinematics import A3UKinematics

ASSET = Path(__file__).resolve().parents[1] / "assets/a3_ultra_passive_feet"
MJCF = ASSET / "mjcf/a3u_29dof.xml"


class PassiveA3UKinematics(A3UKinematics):
    def __init__(self, joint_names=None, body_names=None):
        nn.Module.__init__(self)
        import mujoco

        from whole_body_tracking.robots.a3u_passive import SIM_JOINT_ORDER
        from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import BODY_NAMES

        self.joint_names = tuple(SIM_JOINT_ORDER if joint_names is None else joint_names)
        self.body_names = tuple(BODY_NAMES if body_names is None else body_names)
        self.mjcf_path = MJCF
        if len(self.joint_names) != 33 or set(self.joint_names) != set(SIM_JOINT_ORDER):
            raise ValueError("Passive A3U FK requires all 33 named simulation joints")
        model = mujoco.MjModel.from_xml_path(str(MJCF))
        nodes, self.parents, self.joints = [], [], []
        pos, ori, axes, moving = [], [], [], {}
        for body in range(1, model.nbody):
            if model.body_jntnum[body] != 1:
                raise ValueError("Passive A3U MJCF must have one joint on each moving body")
            jid = int(model.body_jntadr[body])
            if np.any(model.jnt_pos[jid]):
                raise ValueError("Passive A3U FK requires joint origins at their body origins")
            parent = int(model.body_parentid[body])
            floating = model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
            if floating and (nodes or model.body(body).name != "pelvis_link"):
                raise ValueError("Expected exactly one pelvis floating root")
            self.parents.append(-1 if floating else moving[parent])
            self.joints.append(-1 if floating else self.joint_names.index(model.joint(jid).name))
            moving[body] = len(nodes)
            nodes.append(model.body(body).name)
            pos.append(model.body_pos[body].copy())
            ori.append(model.body_quat[body][[1, 2, 3, 0]].copy())
            axes.append(model.jnt_axis[jid].copy())
        self.all_body_names = tuple(nodes)
        self.tracked = [nodes.index(name) for name in self.body_names]
        self.register_buffer("offset_pos", torch.tensor(np.array(pos), dtype=torch.float32))
        self.register_buffer("offset_quat", torch.tensor(np.array(ori), dtype=torch.float32))
        self.register_buffer("axes", torch.tensor(np.array(axes), dtype=torch.float32))
        self.register_buffer(
            "com", torch.tensor(np.array([model.body(name).ipos.copy() for name in self.body_names]), dtype=torch.float32)
        )
        limits = np.array([model.jnt_range[model.joint(name).id] for name in self.joint_names])
        self.register_buffer("q_lo", torch.tensor(limits[:, 0], dtype=torch.float32))
        self.register_buffer("q_hi", torch.tensor(limits[:, 1], dtype=torch.float32))
        mask = torch.zeros(len(self.body_names), 1)
        mask[self.body_names.index("torso_Link")] = 1
        self.register_buffer("torso_mask", mask)
        digest = hashlib.sha256()
        for file in sorted(path for path in ASSET.rglob("*") if path.is_file()):
            digest.update(str(file.relative_to(ASSET)).encode())
            digest.update(file.read_bytes())
        self.asset_hash = digest.hexdigest()
        self._build_collision(model, moving)

    def _build_collision(self, model, moving):
        import mujoco

        bodies, points, radii = [], [], []
        cylinder_bodies, cylinder_pos, cylinder_axes, cylinder_radii, cylinder_half = [], [], [], [], []
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            bi = moving[int(model.geom_bodyid[geom])]
            origin = model.geom_pos[geom]
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, model.geom_quat[geom])
            matrix = matrix.reshape(3, 3)
            size = model.geom_size[geom]
            kind = model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                local, radius = [origin], float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                local, radius = [origin - matrix[:, 2] * size[1], origin + matrix[:, 2] * size[1]], float(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                local = [origin + matrix @ np.array(corner) for corner in product(*[(-s, s) for s in size])]
                radius = 0.0
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(model.geom_dataid[geom])
                first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                vertices = model.mesh_vert[first : first + count]
                if count == 0:
                    raise ValueError("Empty collision mesh")
                lo, hi = vertices.min(0), vertices.max(0)
                local = [origin + matrix @ np.array(corner) for corner in product(*zip(lo, hi))]
                radius = 0.0
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                cylinder_bodies.append(bi)
                cylinder_pos.append(origin.copy())
                cylinder_axes.append(matrix[:, 2])
                cylinder_radii.append(float(size[0]))
                cylinder_half.append(float(size[1]))
                continue
            else:
                raise ValueError(f"Unsupported collision shape in passive A3U: {kind}")
            bodies.extend([bi] * len(local))
            points.extend(local)
            radii.extend([radius] * len(local))
        for name, value, dtype in (
            ("collision_bodies", bodies, torch.long),
            ("collision_local", np.array(points).reshape(-1, 3), torch.float32),
            ("collision_radius", radii, torch.float32),
            ("cylinder_bodies", cylinder_bodies, torch.long),
            ("cylinder_local", np.array(cylinder_pos).reshape(-1, 3), torch.float32),
            ("cylinder_axes", np.array(cylinder_axes).reshape(-1, 3), torch.float32),
            ("cylinder_radius", cylinder_radii, torch.float32),
            ("cylinder_half", cylinder_half, torch.float32),
        ):
            self.register_buffer(name, torch.tensor(value, dtype=dtype))

    def collision_min_z(self, root, q):
        """Conservative lowest collision z for root xyz/xyzw/world-v/world-w.

        Mesh bounding-box corners can sit below the actual mesh, matching the
        reference reset clearance rule; this is not a collision penetration test.
        """
        pos, ori = [root[..., :3]], [unit_quat(root[..., 3:7])]
        for node in range(1, len(self.parents)):
            parent, joint = self.parents[node], self.joints[node]
            pos.append(pos[parent] + rotate(ori[parent], self.offset_pos[node]))
            rot = quat_mul(ori[parent], self.offset_quat[node])
            ori.append(quat_mul(rot, quat_exp(self.axes[node] * q[..., joint : joint + 1])))
        positions, orientations = torch.stack(pos, -2), torch.stack(ori, -2)
        points = positions[..., self.collision_bodies, :] + rotate(
            orientations[..., self.collision_bodies, :], self.collision_local
        )
        z = points[..., 2] - self.collision_radius
        if self.cylinder_bodies.numel():
            rot = orientations[..., self.cylinder_bodies, :]
            center = positions[..., self.cylinder_bodies, :] + rotate(rot, self.cylinder_local)
            az = rotate(rot, self.cylinder_axes)[..., 2].abs().clamp(max=1.0)
            radius_z = self.cylinder_radius * (1 - az.square()).clamp_min(0).sqrt()
            z = torch.cat((z, center[..., 2] - az * self.cylinder_half - radius_z), -1)
        return z.amin(-1)
