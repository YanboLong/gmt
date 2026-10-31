"""Torso tracking and privileged dynamics context for the separate GMT tasks.

The physical state remains a pelvis-link state. Tracking anchor, camera parent,
and physical root are distinct concepts, even when two use the same link name.
"""

import math
from dataclasses import dataclass

import torch

from .geometry import angle_squared, heading, quat_exp, quat_inv, quat_mul, rotate, rotation_6d, unit_quat
from .state import StateLayout, TrackingMath

CONTEXT_FRICTION = slice(0, 1)
CONTEXT_JOINT_OFFSET = slice(1, 30)
CONTEXT_COM = slice(30, 33)
CONTEXT_LOG_MASS = slice(33, 63)
CONTEXT_LOG_ARMATURE = slice(63, 92)
CONTEXT_LOG_FRICTION = slice(92, 121)


def gmt_rotation_6d(quaternion):
    """Reference/GMT ordering: R[..., :, :2].reshape(..., 6).

    The original SuperMimic protocol concatenates columns instead. Preserve that
    old protocol and explicitly interleave rows only for these new tasks.
    """
    columns = rotation_6d(quaternion)
    return columns.unflatten(-1, (2, 3)).transpose(-1, -2).flatten(-2)


@dataclass(frozen=True)
class GmtStateLayout(StateLayout):
    active_joints: int = 29
    mass_bodies: int = 30

    def __post_init__(self):
        if self.active_joints != 29 or self.joints not in (29, 33):
            raise ValueError("GMT A3U requires 29 actions and either 29 or 33 simulated joints")
        if self.mass_bodies != self.joints + 1:
            raise ValueError("GMT dynamics context needs one mass per moving body")

    @property
    def action_dim(self):
        return self.active_joints

    @property
    def observation_dim(self):
        return 3 * self.active_joints + 6

    @property
    def actor_goal_frame_dim(self):
        return 2 * self.active_joints + 6

    @property
    def goal_frame_dim(self):
        return self.actor_goal_frame_dim

    @property
    def critic_goal_frame_dim(self):
        return 2 * self.active_joints + 15

    @property
    def context_dim(self):
        return 1 + self.active_joints + 3 + self.mass_bodies + 2 * self.joints

    @property
    def context_mass(self):
        return slice(33, 33 + self.mass_bodies)

    @property
    def context_armature(self):
        return slice(self.context_mass.stop, self.context_mass.stop + self.joints)

    @property
    def context_joint_friction(self):
        return slice(self.context_armature.stop, self.context_armature.stop + self.joints)

    def pad_joints(self, value):
        if value.shape[-1] == self.joints:
            return value
        if value.shape[-1] != self.active_joints:
            raise ValueError("Reference joints must match the active or full simulation ordering")
        return torch.cat((value, value.new_zeros(*value.shape[:-1], self.joints - self.active_joints)), -1)

    def pack(self, q, dq, root, previous_action):
        if previous_action.shape[-1] != self.active_joints:
            raise ValueError("Previous action must contain only the 29 active joints")
        return super().pack(self.pad_joints(q), self.pad_joints(dq), root, previous_action)


class GmtTrackingMath(TrackingMath):
    def __init__(self, layout, default_q, lower, upper, dt=0.02, kinematics=None, reward_body_velocity="link_origin"):
        if layout.active_joints != 29 or layout.bodies != 14:
            raise ValueError("GMT SuperMimic requires 29 A3U actions and 14 tracked bodies")
        super().__init__(layout, default_q, lower, upper, dt, kinematics, reward_body_velocity)
        self.sonic_rewards = None
        self.anchor_name = "torso_Link"
        self.anchor_index = self.kinematics.body_names.index(self.anchor_name)
        node = self.kinematics.tracked[self.anchor_index]
        chain = []
        while self.kinematics.parents[node] >= 0:
            chain.append(node)
            node = self.kinematics.parents[node]
        self._anchor_chain = tuple(reversed(chain))
        self.obs_noise = torch.cat(
            (
                torch.full_like(default_q[: layout.active_joints], 0.01),
                torch.full_like(default_q[: layout.active_joints], 0.025),
                default_q.new_full((3,), 0.05),
                default_q.new_full((3,), 0.2),
                torch.zeros_like(default_q[: layout.active_joints]),
            )
        )
        self.context_scale = torch.cat(
            (
                default_q.new_tensor([0.45]),
                torch.full_like(default_q[: layout.active_joints], 0.01),
                default_q.new_full((3,), 0.05),
                default_q.new_full((layout.mass_bodies + layout.joints,), math.log(1.2)),
                default_q.new_full((layout.joints,), math.log(2.0)),
            )
        )

    def configure_sonic_rewards(self, kp, kd, action_scale):
        from .sonic_rewards import REWARD_WEIGHTS, SonicRewards

        if self.sonic_rewards is not None:
            raise RuntimeError("SONIC rewards have already been configured")
        self.sonic_rewards = SonicRewards(
            self.kinematics.joint_names[:29], self.kinematics.body_names, self.default_q[:29], kp, kd, action_scale
        )
        self.reward_term_names = (*self.reward_term_names, *REWARD_WEIGHTS)
        self.max_step_reward += REWARD_WEIGHTS["tracking_vr_5point_local"] * self.dt

    def bodies(self, state, context=None):
        # Legacy FK interprets its last three context elements as the torso COM.
        return super().bodies(state, None if context is None else context[..., :33])

    def normalize_context(self, context):
        return torch.cat(
            (
                (context[..., CONTEXT_FRICTION] - 0.75) / 0.45,
                context[..., CONTEXT_JOINT_OFFSET] / 0.01,
                context[..., CONTEXT_COM] / 0.05,
                context[..., self.layout.context_mass] / math.log(1.2),
                context[..., self.layout.context_armature] / math.log(1.2),
                context[..., self.layout.context_joint_friction] / math.log(2.0),
            ),
            -1,
        )

    def observation(self, state, context, reference):
        del context, reference
        q, dq, root, previous = self.layout.unpack(state)
        inv = quat_inv(unit_quat(root[..., 3:7]))
        gravity = rotate(inv, state.new_tensor([0.0, 0.0, -1.0]))
        omega = rotate(inv, root[..., 10:13])
        n = self.layout.active_joints
        return torch.cat((q[..., :n], dq[..., :n] * 0.05, gravity, omega, previous), -1)

    def features(self, state):
        q, dq, root, _ = self.layout.unpack(state)
        quaternion = unit_quat(root[..., 3:7])
        inv = quat_inv(quaternion)
        tilt = quat_mul(quat_inv(heading(quaternion)), quaternion)
        return torch.cat(
            (
                root[..., 2:3],
                gmt_rotation_6d(tilt),
                rotate(inv, root[..., 7:10]),
                rotate(inv, root[..., 10:13]),
                q,
                dq,
            ),
            -1,
        )

    def anchor(self, state):
        """Torso-only FK, avoiding both legs and arms in every command window."""
        q, dq, root, _ = self.layout.unpack(state)
        position, orientation = root[..., :3], unit_quat(root[..., 3:7])
        velocity, omega = root[..., 7:10], root[..., 10:13]
        kin = self.kinematics
        for node in self._anchor_chain:
            offset = rotate(orientation, kin.offset_pos[node])
            position = position + offset
            orientation = quat_mul(orientation, kin.offset_quat[node])
            velocity = velocity + torch.cross(omega, offset, dim=-1)
            joint = kin.joints[node]
            if joint >= 0:
                omega = omega + rotate(orientation, kin.axes[node]) * dq[..., joint : joint + 1]
                orientation = quat_mul(orientation, quat_exp(kin.axes[node] * q[..., joint : joint + 1]))
        if self.reward_body_velocity == "center_of_mass":
            velocity = velocity + torch.cross(omega, rotate(orientation, kin.com[self.anchor_index]), dim=-1)
        return torch.cat((position, unit_quat(orientation), velocity, omega), -1)

    def actor_goal(self, state, refs_window):
        """Current frame plus the next nine frames, in current robot torso axes."""
        q, dq, _, _ = self.layout.unpack(refs_window)
        anchor = self.anchor(state)
        reference = self.anchor(refs_window)
        relative = quat_mul(quat_inv(anchor[..., None, 3:7]), reference[..., 3:7])
        n = self.layout.active_joints
        return torch.cat((q[..., :n], dq[..., :n], gmt_rotation_6d(relative)), -1).flatten(-2)

    def critic_goal(self, state, refs_window):
        q, dq, _, _ = self.layout.unpack(refs_window)
        anchor, reference = self.anchor(state), self.anchor(refs_window)
        inv = quat_inv(anchor[..., None, 3:7])
        inv_ref = quat_inv(reference[..., 3:7])
        return torch.cat(
            (
                q[..., : self.layout.active_joints],
                dq[..., : self.layout.active_joints],
                rotate(inv, reference[..., :3] - anchor[..., None, :3]),
                rotate(inv_ref, reference[..., 7:10]),
                rotate(inv_ref, reference[..., 10:13]),
                gmt_rotation_6d(quat_mul(inv, reference[..., 3:7])),
            ),
            -1,
        ).flatten(-2)

    def goal(self, current_reference, future_reference):
        raise RuntimeError("GMT commands require actor_goal(robot_state, refs) or critic_goal(robot_state, refs)")

    def termination_features(self, state, reference):
        anchor, target = self.anchor(state), self.anchor(reference)
        gravity = state.new_tensor([0.0, 0.0, -1.0])
        gb = rotate(quat_inv(anchor[..., 3:7]), gravity)
        gr = rotate(quat_inv(target[..., 3:7]), gravity)
        return torch.stack((anchor[..., 2] - target[..., 2], gb[..., 2] - gr[..., 2]), -1)

    def reward_terms(self, state, action, next_state, reference, context=None, *, diagnostics=None):
        q, dq, _, _ = self.layout.unpack(next_state)
        rq, rdq, _, _ = self.layout.unpack(reference)
        previous = self.layout.unpack(state)[3]
        b, r = self.bodies(next_state, context), self.bodies(reference)
        anchor, target = b[..., self.anchor_index, :], r[..., self.anchor_index, :]
        delta = heading(quat_mul(anchor[..., 3:7], quat_inv(target[..., 3:7])))
        origin = torch.cat((anchor[..., :2], target[..., 2:3]), -1)
        relative_pos = origin.unsqueeze(-2) + rotate(delta.unsqueeze(-2), r[..., :3] - target[..., None, :3])
        relative_ori = quat_mul(delta.unsqueeze(-2), r[..., 3:7])
        if diagnostics is not None:
            diagnostics.update(
                error_anchor_pos=(anchor[..., :3] - target[..., :3]).norm(dim=-1),
                error_anchor_xy=(anchor[..., :2] - target[..., :2]).norm(dim=-1),
                error_anchor_rot=angle_squared(anchor[..., 3:7], target[..., 3:7]).sqrt(),
                error_anchor_lin_vel=(anchor[..., 7:10] - target[..., 7:10]).norm(dim=-1),
                error_anchor_ang_vel=(anchor[..., 10:13] - target[..., 10:13]).norm(dim=-1),
                error_body_pos=(relative_pos - b[..., :3]).norm(dim=-1).mean(-1),
                error_body_rot=angle_squared(relative_ori, b[..., 3:7]).sqrt().mean(-1),
                error_body_pos_global=(r[..., :3] - b[..., :3]).norm(dim=-1).mean(-1),
                error_body_rot_global=angle_squared(r[..., 3:7], b[..., 3:7]).sqrt().mean(-1),
                error_body_lin_vel=(r[..., 7:10] - b[..., 7:10]).norm(dim=-1).mean(-1),
                error_body_ang_vel=(r[..., 10:13] - b[..., 10:13]).norm(dim=-1).mean(-1),
                error_joint_pos=(q - rq)[..., : self.layout.active_joints].norm(dim=-1),
                error_joint_vel=(dq - rdq)[..., : self.layout.active_joints].norm(dim=-1),
                error_joint_pos_rms=(q - rq)[..., : self.layout.active_joints].square().mean(-1).sqrt(),
                error_joint_vel_rms=(dq - rdq)[..., : self.layout.active_joints].square().mean(-1).sqrt(),
            )
            diagnostics["mpjpe"] = diagnostics["error_body_pos"] * 1000
        terms = {
            "motion_body_pos": self.dt * torch.exp(-(relative_pos - b[..., :3]).square().sum(-1).mean(-1) / 0.3**2),
            "motion_body_ori": self.dt * torch.exp(-angle_squared(relative_ori, b[..., 3:7]).mean(-1) / 0.4**2),
            "motion_body_lin_vel": self.dt * torch.exp(-(r[..., 7:10] - b[..., 7:10]).square().sum(-1).mean(-1)),
            "motion_body_ang_vel": self.dt
            * torch.exp(-(r[..., 10:13] - b[..., 10:13]).square().sum(-1).mean(-1) / 3.14**2),
            "motion_global_root_pos": self.dt
            * 0.5
            * torch.exp(-(target[..., :3] - anchor[..., :3]).square().sum(-1) / 0.3**2),
            "motion_global_root_ori": self.dt
            * 0.5
            * torch.exp(-angle_squared(target[..., 3:7], anchor[..., 3:7]) / 0.4**2),
            "action_rate_l2": -self.dt * 0.1 * (action - previous).square().sum(-1),
            "joint_limit": -self.dt * 2 * ((q - self.upper).relu() + (self.lower - q).relu()).sum(-1),
        }
        if self.sonic_rewards is not None:
            calibration = torch.zeros_like(action) if context is None else context[..., CONTEXT_JOINT_OFFSET]
            extra_terms = self.sonic_rewards(q, dq, action, b, r, calibration)
            terms.update({name: self.dt * value for name, value in extra_terms.items()})
        return terms

    def critic_features(self, state, reference, goal, context):
        q, _, _, _ = self.layout.unpack(state)
        rq, _, _, _ = self.layout.unpack(reference)
        b, r = self.bodies(state), self.bodies(reference)
        anchor, target = b[..., self.anchor_index, :], r[..., self.anchor_index, :]
        delta = heading(quat_mul(anchor[..., 3:7], quat_inv(target[..., 3:7])))
        origin = torch.cat((anchor[..., :2], target[..., 2:3]), -1)
        ref_pos = origin.unsqueeze(-2) + rotate(delta.unsqueeze(-2), r[..., :3] - target[..., None, :3])
        inv = quat_inv(anchor[..., 3:7])
        errors = torch.cat(
            (
                (rq - q)[..., : self.layout.active_joints],
                rotate(inv.unsqueeze(-2), ref_pos - b[..., :3]).flatten(-2),
                rotate(inv, target[..., :3] - anchor[..., :3]),
                gmt_rotation_6d(quat_mul(inv, target[..., 3:7])),
            ),
            -1,
        )
        return torch.cat((self.features(state), errors, self.normalize_context(context), goal), -1)
