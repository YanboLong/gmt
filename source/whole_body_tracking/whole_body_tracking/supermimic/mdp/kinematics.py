"""A3U differentiable FK from its training URDF and merged USD mass properties.

No physics step is needed. All predicted bodies share one articulated pose. Root
velocities are at the link origin; body velocities support link and COM semantics.
"""

import hashlib
import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from .geometry import quat_exp, quat_mul, rotate, unit_quat

# Keep this pure module loadable independently of Isaac task registration.
ASSET = Path(__file__).resolve().parents[2] / "assets/a3_ultra_description/rigid"
URDF = ASSET / "urdf/a3u_29dof.urdf"
USD = ASSET / "usd/a3u_29dof.usd"
MJCF = ASSET / "mjcf/a3u_29dof.xml"


def _xyz(element, attribute, default="0 0 0"):
    return [float(x) for x in (element.get(attribute, default) if element is not None else default).split()]


@lru_cache(maxsize=8)
def _description(joint_names, body_names):
    from pxr import Usd, UsdPhysics

    tree = ET.parse(URDF).getroot()
    edges = {j.find("child").get("link"): j for j in tree.findall("joint")}
    needed = set(body_names)
    for name in body_names:
        while name in edges:
            name = edges[name].find("parent").get("link")
            needed.add(name)
    roots = needed - edges.keys()
    if roots != {"pelvis_link"} or body_names[0] != "pelvis_link":
        raise ValueError("A3U FK requires pelvis_link as the root and first tracked body")
    nodes, parents, joints, positions, rotations, axes = (
        ["pelvis_link"],
        [-1],
        [-1],
        [[0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0, 1.0]],
        [[0.0, 0.0, 1.0]],
    )
    while len(nodes) < len(needed):
        added = False
        for name, joint in edges.items():
            parent = joint.find("parent").get("link")
            if name not in needed or name in nodes or parent not in nodes:
                continue
            kind = joint.get("type")
            if kind not in {"fixed", "revolute", "continuous"}:
                raise ValueError(f"Unsupported A3U joint type: {kind}")
            jname = joint.get("name")
            if kind != "fixed" and jname not in joint_names:
                raise ValueError(f"Unmodelled moving joint on tracked chain: {jname}")
            origin = joint.find("origin")
            r, p, y = [v / 2 for v in _xyz(origin, "rpy")]
            cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
            rotations.append(
                [
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy,
                    cr * cp * cy + sr * sp * sy,
                ]
            )
            positions.append(_xyz(origin, "xyz"))
            axes.append(_xyz(joint.find("axis"), "xyz", "1 0 0"))
            parents.append(nodes.index(parent))
            joints.append(joint_names.index(jname) if kind != "fixed" else -1)
            nodes.append(name)
            added = True
        if not added:
            raise ValueError("Disconnected or cyclic A3U kinematic tree")
    stage = Usd.Stage.Open(str(USD))
    com = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            com[prim.GetName()] = list(UsdPhysics.MassAPI(prim).GetCenterOfMassAttr().Get())
    digest = hashlib.sha256(URDF.read_bytes() + USD.read_bytes()).hexdigest()
    return nodes, parents, joints, positions, rotations, axes, [com[n] for n in body_names], digest


class A3UKinematics(nn.Module):
    def __init__(self, joint_names=None, body_names=None):
        super().__init__()
        from whole_body_tracking.robots.a3u_names import JOINT_ORDER, TRACKED_BODY_NAMES

        self.joint_names = tuple(JOINT_ORDER if joint_names is None else joint_names)
        self.body_names = tuple(TRACKED_BODY_NAMES if body_names is None else body_names)
        nodes, self.parents, self.joints, pos, rot, axes, com, self.asset_hash = _description(
            self.joint_names, self.body_names
        )
        self.tracked = [nodes.index(n) for n in self.body_names]
        self.register_buffer("offset_pos", torch.tensor(pos, dtype=torch.float32))
        self.register_buffer("offset_quat", torch.tensor(rot, dtype=torch.float32))
        axis = torch.tensor(axes, dtype=torch.float32)
        self.register_buffer("axes", axis / axis.norm(dim=-1, keepdim=True))
        self.register_buffer("com", torch.tensor(com, dtype=torch.float32))
        mask = torch.zeros(len(self.body_names), 1)
        mask[self.body_names.index("torso_Link")] = 1
        self.register_buffer("torso_mask", mask)

    def forward(self, root, q, dq, context=None, *, com_velocity=True):
        pos, ori, vel, omega = [root[..., :3]], [unit_quat(root[..., 3:7])], [root[..., 7:10]], [root[..., 10:13]]
        for i in range(1, len(self.parents)):
            parent, j = self.parents[i], self.joints[i]
            offset = rotate(ori[parent], self.offset_pos[i])
            p = pos[parent] + offset
            rotation = quat_mul(ori[parent], self.offset_quat[i])
            v = vel[parent] + torch.cross(omega[parent], offset, dim=-1)
            w = omega[parent]
            if j >= 0:
                axis = rotate(rotation, self.axes[i])
                w = w + axis * dq[..., j : j + 1]
                rotation = quat_mul(rotation, quat_exp(self.axes[i] * q[..., j : j + 1]))
            pos.append(p)
            ori.append(rotation)
            vel.append(v)
            omega.append(w)
        p, r, v, w = (torch.stack([values[i] for i in self.tracked], -2) for values in (pos, ori, vel, omega))
        if com_velocity:
            com = self.com
            if context is not None:
                com = com + self.torso_mask * context[..., None, -3:]
            v = v + torch.cross(w, rotate(r, com), dim=-1)
        return torch.cat((p, unit_quat(r), v, w), -1)

    def positions(self, root, q):
        """Tracked link positions without unused velocity/orientation outputs."""
        pos, ori = [root[..., :3]], [unit_quat(root[..., 3:7])]
        for i in range(1, len(self.parents)):
            parent, j = self.parents[i], self.joints[i]
            pos.append(pos[parent] + rotate(ori[parent], self.offset_pos[i]))
            rotation = quat_mul(ori[parent], self.offset_quat[i])
            if j >= 0:
                rotation = quat_mul(rotation, quat_exp(self.axes[i] * q[..., j : j + 1]))
            ori.append(rotation)
        return torch.stack([pos[i] for i in self.tracked], -2)

    def root_from_com(self, root):
        """Convert a reference NPZ pelvis COM velocity to link-origin velocity."""
        velocity = root[..., 7:10] - torch.cross(
            root[..., 10:13], rotate(unit_quat(root[..., 3:7]), self.com[0]), dim=-1
        )
        return torch.cat((root[..., :7], velocity, root[..., 10:13]), -1)

    def root_to_com(self, root):
        """Inverse conversion for Isaac Lab's root-state reset writer."""
        velocity = root[..., 7:10] + torch.cross(
            root[..., 10:13], rotate(unit_quat(root[..., 3:7]), self.com[0]), dim=-1
        )
        return torch.cat((root[..., :7], velocity, root[..., 10:13]), -1)
