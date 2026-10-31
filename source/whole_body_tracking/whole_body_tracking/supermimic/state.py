"""Compact articulated state, reference-only goals, and differentiable MDP heads.

State is [q, dq, pelvis link pose/velocity(13), previous action(29)].
Passive-foot tasks have 33 simulated coordinates; historical rigid-foot states have 29.
Body states are derived by FK, never predicted independently. All quaternions are xyzw.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .geometry import angle_squared, heading, quat_inv, quat_log, quat_mul, rotate, rotation_6d, unit_quat
from .kinematics import A3UKinematics


@dataclass(frozen=True)
class StateLayout:
    joints: int = 29
    bodies: int = 14

    @property
    def action_dim(self):
        """Controlled joints; specialized layouts may also simulate passive joints."""
        return self.joints

    @property
    def physical_dim(self):
        return 2 * self.joints + 13

    @property
    def state_dim(self):
        return self.physical_dim + self.action_dim

    @property
    def observation_dim(self):
        return 3 * self.action_dim + 12  # proprioception plus reference-relative orientation (6D)

    @property
    def goal_frame_dim(self):
        return 2 * self.action_dim + 15  # root displacement/orientation, local v/omega, active q/dq

    @property
    def context_dim(self):
        return self.action_dim + 4

    @property
    def feature_dim(self):
        return 1 + 6 + 6 + 2 * self.joints  # height, tilt, velocities, q/dq

    @property
    def delta_dim(self):
        return 12 + 2 * self.joints  # position, SO(3), v/omega, q/dq increments

    def unpack(self, state):
        j = self.joints
        return (
            state[..., :j],
            state[..., j : 2 * j],
            state[..., 2 * j : self.physical_dim],
            state[..., self.physical_dim :],
        )

    def pack(self, q, dq, root, previous_action):
        return torch.cat((q, dq, root, previous_action), -1)


@dataclass(frozen=True)
class PassiveStateLayout(StateLayout):
    """Legacy actor protocol with all 33 physical coordinates in the dynamics."""
    joints: int = 33

    def __post_init__(self):
        if self.joints != 33:
            raise ValueError("Passive A3U requires 29 active plus four passive joints")

    @property
    def action_dim(self):
        return 29

    def pack(self, q, dq, root, previous_action):
        def padded(value):
            if value.shape[-1] == self.joints:
                return value
            if value.shape[-1] != self.action_dim:
                raise ValueError("Passive A3U references require 29 active or 33 simulated coordinates")
            return torch.cat((value, value.new_zeros(*value.shape[:-1], self.joints - self.action_dim)), -1)
        if previous_action.shape[-1] != self.action_dim:
            raise ValueError("Passive A3U has 29 policy actions")
        return super().pack(padded(q), padded(dq), root, previous_action)


class TrackingMath(nn.Module):
    def __init__(self, layout, default_q, lower, upper, dt=0.02, kinematics=None, reward_body_velocity="link_origin"):
        super().__init__()
        self.layout, self.dt = layout, dt
        self.max_step_reward = 5 * dt
        self.reward_term_names = (
            "motion_body_pos", "motion_body_ori", "motion_body_lin_vel", "motion_body_ang_vel",
            "motion_global_root_pos", "motion_global_root_ori", "action_rate_l2", "joint_limit",
        )
        self.reward_body_velocity = reward_body_velocity
        self.kinematics = (kinematics or A3UKinematics()).to(default_q.device)
        if layout.joints != len(self.kinematics.joint_names) or layout.bodies != len(self.kinematics.body_names):
            raise ValueError("State layout and A3U kinematic description disagree")
        self.register_buffer("default_q", default_q.clone())
        self.register_buffer("lower", lower.clone())
        self.register_buffer("upper", upper.clone())
        active_default = default_q[:layout.action_dim]
        self.register_buffer(
            "obs_noise",
            torch.cat(
                (
                    torch.full_like(active_default, 0.01),
                    torch.full_like(active_default, 0.5),
                    default_q.new_full((3,), 0.2),
                    default_q.new_full((3,), 0.05),
                    torch.zeros_like(active_default),
                    default_q.new_full((6,), 0.05),
                )
            ),
        )
        self.register_buffer(
            "context_scale",
            torch.cat(
                (default_q.new_ones(1), torch.full_like(active_default, 0.01), default_q.new_tensor([0.025, 0.05, 0.05]))
            ),
        )
        self.register_buffer(
            "error_floor",
            torch.cat(
                (
                    default_q.new_full((3,), 0.003),
                    default_q.new_full((3,), 0.005),
                    default_q.new_full((3,), 0.02),
                    default_q.new_full((3,), 0.05),
                    torch.full_like(default_q, 0.003),
                    torch.full_like(default_q, 0.05),
                )
            ),
        )

    def bodies(self, state, context=None):
        q, dq, root, _ = self.layout.unpack(state)
        return self.kinematics(root, q, dq, context, com_velocity=self.reward_body_velocity == "center_of_mass")

    def normalize_context(self, context):
        # Same affine map as vibed.normalize_xi; COM x has the same denominator
        # as y/z even though its randomization range is half as wide.
        return torch.cat(((context[..., :1] - 0.75) / 0.45, context[..., 1:-3] / 0.01, context[..., -3:] / 0.05), -1)

    def features(self, state):
        q, dq, root, _ = self.layout.unpack(state)
        quat = unit_quat(root[..., 3:7])
        inv = quat_inv(quat)
        tilt = quat_mul(quat_inv(heading(quat)), quat)
        return torch.cat(
            (
                root[..., 2:3],
                rotation_6d(tilt),
                rotate(inv, root[..., 7:10]),
                rotate(inv, root[..., 10:13]),
                q,
                dq,
            ),
            -1,
        )

    def observation(self, state, context, reference):
        q, dq, root, prev = self.layout.unpack(state)
        n = self.layout.action_dim
        _, _, ref_root, _ = self.layout.unpack(reference)
        inv = quat_inv(unit_quat(root[..., 3:7]))
        gravity = rotate(inv, state.new_tensor([0.0, 0.0, -1.0]))
        omega = rotate(inv, root[..., 10:13])
        relative = rotation_6d(quat_mul(inv, unit_quat(ref_root[..., 3:7])))
        return torch.cat(
            (q[..., :n] - self.default_q[:n] - context[..., 1 : 1 + n], dq[..., :n], omega, gravity, prev, relative), -1
        )

    def noisy_observation(self, state, context, reference):
        obs = self.observation(state, context, reference)
        return obs + (2 * torch.rand_like(obs) - 1) * self.obs_noise

    def goal(self, current_reference, future_reference):
        """Only reference frames enter this function; never the robot's current pose.

        Future window is t+1 .. t+K expressed in the current reference heading frame.
        """
        _, _, current, _ = self.layout.unpack(current_reference)
        q, dq, root, _ = self.layout.unpack(future_reference)
        inv_heading = quat_inv(heading(unit_quat(current[..., 3:7]))).unsqueeze(-2)
        inv_root = quat_inv(unit_quat(root[..., 3:7]))
        pos = rotate(inv_heading, root[..., :3] - current[..., None, :3])
        ori = rotation_6d(quat_mul(inv_heading, unit_quat(root[..., 3:7])))
        return torch.cat(
            (
                pos,
                ori,
                rotate(inv_root, root[..., 7:10]),
                rotate(inv_root, root[..., 10:13]),
                q[..., :self.layout.action_dim] - self.default_q[:self.layout.action_dim],
                dq[..., :self.layout.action_dim] / 10,
            ),
            -1,
        ).flatten(-2)

    def termination_features(self, state, reference):
        _, _, root, _ = self.layout.unpack(state)
        _, _, ref, _ = self.layout.unpack(reference)
        gravity = state.new_tensor([0.0, 0.0, -1.0])
        gb = rotate(quat_inv(unit_quat(root[..., 3:7])), gravity)
        gr = rotate(quat_inv(unit_quat(ref[..., 3:7])), gravity)
        return torch.stack((root[..., 2] - ref[..., 2], gb[..., 2] - gr[..., 2]), -1)

    def terminated(self, state, reference):
        error = self.termination_features(state, reference).abs()
        return (error[..., 0] > 0.25) | (error[..., 1] > 0.8)

    def continuation(self, state, reference):
        error = self.termination_features(state, reference).abs()
        return torch.sigmoid((0.25 - error[..., 0]) / 0.02) * torch.sigmoid((0.8 - error[..., 1]) / 0.04)

    def reward(self, state, action, next_state, reference, context=None):
        return sum(self.reward_terms(state, action, next_state, reference, context).values())

    def reward_terms(self, state, action, next_state, reference, context=None, *, diagnostics=None):
        """Weighted per-transition terms, including dt exactly once."""
        q, _, _, _ = self.layout.unpack(next_state)
        _, _, _, prev = self.layout.unpack(state)
        b, r = self.bodies(next_state, context), self.bodies(reference)
        delta = heading(quat_mul(b[..., 0, 3:7], quat_inv(r[..., 0, 3:7])))
        origin = torch.cat((b[..., :1, :2], r[..., :1, 2:3]), -1)
        relative_pos = origin + rotate(delta.unsqueeze(-2), r[..., :3] - r[..., :1, :3])
        relative_ori = quat_mul(delta.unsqueeze(-2), r[..., 3:7])
        if diagnostics is not None:
            # Reuse this pre-reset FK pass. Diagnostics never enter the reward sum.
            _, dq, root, _ = self.layout.unpack(next_state)
            rq, rdq, ref_root, _ = self.layout.unpack(reference)
            diagnostics.update(
                error_anchor_pos=(root[..., :3] - ref_root[..., :3]).norm(dim=-1),
                error_anchor_xy=(root[..., :2] - ref_root[..., :2]).norm(dim=-1),
                error_anchor_rot=angle_squared(root[..., 3:7], ref_root[..., 3:7]).sqrt(),
                error_anchor_lin_vel=(root[..., 7:10] - ref_root[..., 7:10]).norm(dim=-1),
                error_anchor_ang_vel=(root[..., 10:13] - ref_root[..., 10:13]).norm(dim=-1),
                error_body_pos=(relative_pos - b[..., :3]).norm(dim=-1).mean(-1),
                error_body_rot=angle_squared(relative_ori, b[..., 3:7]).sqrt().mean(-1),
                error_body_pos_global=(r[..., :3] - b[..., :3]).norm(dim=-1).mean(-1),
                error_body_rot_global=angle_squared(r[..., 3:7], b[..., 3:7]).sqrt().mean(-1),
                error_body_lin_vel=(r[..., 7:10] - b[..., 7:10]).norm(dim=-1).mean(-1),
                error_body_ang_vel=(r[..., 10:13] - b[..., 10:13]).norm(dim=-1).mean(-1),
                error_joint_pos=(q - rq)[..., :self.layout.action_dim].norm(dim=-1),
                error_joint_vel=(dq - rdq)[..., :self.layout.action_dim].norm(dim=-1),
                error_joint_pos_rms=(q - rq)[..., :self.layout.action_dim].square().mean(-1).sqrt(),
                error_joint_vel_rms=(dq - rdq)[..., :self.layout.action_dim].square().mean(-1).sqrt(),
            )
            diagnostics["mpjpe"] = diagnostics["error_body_pos"] * 1000
        return {
            "motion_body_pos": self.dt * torch.exp(-(relative_pos - b[..., :3]).square().sum(-1).mean(-1) / 0.3**2),
            "motion_body_ori": self.dt * torch.exp(-angle_squared(relative_ori, b[..., 3:7]).mean(-1) / 0.4**2),
            "motion_body_lin_vel": self.dt * torch.exp(-(r[..., 7:10] - b[..., 7:10]).square().sum(-1).mean(-1)),
            "motion_body_ang_vel": self.dt
            * torch.exp(-(r[..., 10:13] - b[..., 10:13]).square().sum(-1).mean(-1) / 3.14**2),
            "motion_global_root_pos": self.dt
            * 0.5
            * torch.exp(-(r[..., 0, :3] - b[..., 0, :3]).square().sum(-1) / 0.3**2),
            "motion_global_root_ori": self.dt
            * 0.5
            * torch.exp(-angle_squared(r[..., 0, 3:7], b[..., 0, 3:7]) / 0.4**2),
            "action_rate_l2": -self.dt * 0.1 * (action - prev).square().sum(-1),
            "joint_limit": -self.dt * 2 * ((q - self.upper).relu() + (self.lower - q).relu()).sum(-1),
        }

    def delta(self, state, target):
        """Local tangent increments, also used for prediction-error normalization."""
        q, dq, root, _ = self.layout.unpack(state)
        tq, tdq, dest, _ = self.layout.unpack(target)
        inv = quat_inv(unit_quat(root[..., 3:7]))
        return torch.cat(
            (
                rotate(quat_inv(heading(root[..., 3:7])), dest[..., :3] - root[..., :3]),
                quat_log(quat_mul(inv, unit_quat(dest[..., 3:7]))),
                rotate(inv, dest[..., 7:10] - root[..., 7:10]),
                rotate(inv, dest[..., 10:13] - root[..., 10:13]),
                tq - q,
                tdq - dq,
            ),
            -1,
        )

    def state_error(self, predicted, target):
        return self.delta(target, predicted).square().mean(-1)

    def critic_features(self, state, reference, goal, context):
        q, _, root, _ = self.layout.unpack(state)
        rq, _, ref, _ = self.layout.unpack(reference)
        inv = quat_inv(unit_quat(root[..., 3:7]))
        inverse_heading = quat_inv(heading(root[..., 3:7]))
        b, r = self.kinematics.positions(root, q), self.kinematics.positions(ref, rq)
        delta = heading(quat_mul(root[..., 3:7], quat_inv(ref[..., 3:7])))
        origin = torch.cat((root[..., :2], ref[..., 2:3]), -1)
        ref_pos = origin.unsqueeze(-2) + rotate(delta.unsqueeze(-2), r - ref[..., None, :3])
        body_error = rotate(inverse_heading.unsqueeze(-2), ref_pos - b).flatten(-2)
        errors = torch.cat(
            (
                rq - q,
                body_error,
                rotate(inverse_heading, ref[..., :3] - root[..., :3]),
                rotation_6d(quat_mul(inv, unit_quat(ref[..., 3:7]))),
            ),
            -1,
        )
        return torch.cat((self.features(state), errors, self.normalize_context(context), goal), -1)
