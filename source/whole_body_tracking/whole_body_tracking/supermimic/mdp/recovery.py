"""Rewards and termination for the dedicated flat GMT fall-recovery task.

The recovery label belongs to the complete episode. It selects a reward/terminal
rule, not an extra physical context or an input to the deployed actor.
"""

import math

import torch

from .geometry import quat_exp, quat_inv, quat_mul, rotate, unit_quat
from .gmt_state import GmtTrackingMath
from ..task_config.mdp import RecoveryConfig, restore_recovery_contract  # compatibility export


def fallen_orientation(count, *, device, dtype=torch.float32):
    """Side/front/back lying orientations, with body up 75–105 degrees from up."""
    phi = torch.empty(count, device=device, dtype=dtype).uniform_(-math.pi, math.pi)
    theta = torch.empty(count, device=device, dtype=dtype).uniform_(5 * math.pi / 12, 7 * math.pi / 12)
    twist = torch.empty(count, device=device, dtype=dtype).uniform_(-math.pi, math.pi)
    zeros = torch.zeros_like(phi)
    axis = torch.stack((phi.cos(), phi.sin(), zeros), -1)
    return quat_mul(quat_exp(axis * theta[:, None]), quat_exp(torch.stack((zeros, zeros, twist), -1)))


def recovery_start_frames(frames, lengths, recovering, grace_steps):
    """Leave room for the grace window without extending or padding short clips."""
    latest = (lengths - 1 - grace_steps).clamp_min(0)
    return torch.where(recovering, torch.minimum(frames, latest), frames)


class RecoveryTrackingMath(GmtTrackingMath):
    def __init__(self, *args, recovery=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.recovery = RecoveryConfig() if recovery is None else recovery
        self.recovery_steps = self.recovery.grace_steps(self.dt)
        recovery_max = self.mdp_cfg.recovery.height_weight + 2 * self.mdp_cfg.recovery.gravity_weight
        self.max_step_reward = max(self.max_step_reward, recovery_max * self.dt)
        self.register_buffer("stand_anchor_z", self._standing_height())

    @torch.no_grad()
    def _standing_height(self):
        q = self.default_q.reshape(1, -1)
        root = q.new_zeros(1, 13)
        root[:, 2], root[:, 6] = 1.0, 1.0
        root[:, 2] -= self.kinematics.collision_min_z(root, q)
        previous = q.new_zeros(1, self.layout.state_dim - self.layout.physical_dim)
        state = self.layout.pack(q, torch.zeros_like(q), root, previous)
        return self.anchor(state)[0, 2].detach()

    def recovery_features(self, state, reference):
        anchor, target = self.anchor(state), self.anchor(reference)
        up = state.new_tensor([0.0, 0.0, 1.0])
        gravity = rotate(quat_inv(unit_quat(anchor[..., 3:7])), up)
        target_gravity = rotate(quat_inv(unit_quat(target[..., 3:7])), up)
        height_error = (anchor[..., 2] - target[..., 2]).square()
        gravity_error = (gravity - target_gravity).square().sum(-1)
        return anchor[..., 2], gravity[..., 2], height_error, gravity_error, (gravity * target_gravity).sum(-1)

    def absolute_fall_components(self, state):
        anchor = self.anchor(state)
        up_z = rotate(unit_quat(anchor[..., 3:7]), state.new_tensor([0.0, 0.0, 1.0]))[..., 2]
        low = anchor[..., 2] < self.recovery.height_fraction * self.stand_anchor_z
        tilted = up_z < self.recovery.upright_min
        return low, tilted

    def terminated(self, state, reference, recovering=None, episode_step=None):
        tracking = super().terminated(state, reference)
        if recovering is None:
            return tracking
        if episode_step is None:
            raise ValueError("Recovery termination requires the pre-transition episode_step")
        low, tilted = self.absolute_fall_components(state)
        grace = episode_step < self.recovery_steps
        return torch.where(recovering.bool(), (~grace) & (low | tilted), tracking)

    def continuation(self, state, reference, recovering=None, episode_step=None):
        tracking = super().continuation(state, reference)
        if recovering is None:
            return tracking
        if episode_step is None:
            raise ValueError("Recovery continuation requires the pre-transition episode_step")
        anchor = self.anchor(state)
        up_z = rotate(unit_quat(anchor[..., 3:7]), state.new_tensor([0.0, 0.0, 1.0]))[..., 2]
        alive = torch.sigmoid((anchor[..., 2] - self.recovery.height_fraction * self.stand_anchor_z) / self.mdp_cfg.recovery.height_soft_width)
        alive = alive * torch.sigmoid((up_z - self.recovery.upright_min) / self.mdp_cfg.recovery.tilt_soft_width)
        alive = torch.where(episode_step < self.recovery_steps, torch.ones_like(alive), alive)
        return torch.where(recovering.bool(), alive, tracking)

    def reward_terms(self, state, action, next_state, reference, context=None, *, diagnostics=None, recovering=None):
        terms = super().reward_terms(state, action, next_state, reference, context, diagnostics=diagnostics)
        if recovering is None:
            return terms
        _, _, height_error, gravity_error, gravity_dot = self.recovery_features(next_state, reference)
        close = (height_error < self.recovery.align_height**2) & (gravity_error < self.recovery.align_gravity**2)
        getup = recovering.bool() & ~close
        for key in ("motion_body_pos", "motion_body_ori", "motion_body_lin_vel", "motion_body_ang_vel"):
            terms[key] = torch.where(getup, torch.zeros_like(terms[key]), terms[key])
        height = self.dt * self.mdp_cfg.recovery.height_weight * torch.exp(-height_error / self.recovery.height_std**2)
        gravity = self.dt * self.mdp_cfg.recovery.gravity_weight * (1 + gravity_dot)
        terms["motion_global_root_pos"] = torch.where(getup, height, terms["motion_global_root_pos"])
        terms["motion_global_root_ori"] = torch.where(getup, gravity, terms["motion_global_root_ori"])
        return terms
