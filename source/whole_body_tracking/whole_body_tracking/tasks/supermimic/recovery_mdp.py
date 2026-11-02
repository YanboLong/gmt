"""Fall-recovery task extensions to passive-foot flat tracking."""

import torch

from whole_body_tracking.supermimic.mdp.recovery import (
    RecoveryConfig,
    RecoveryTrackingMath,
    fallen_orientation,
    recovery_start_frames,
)

from . import gmt_mdp
from .passive_mdp import PassiveMotionCommand, capture_finite_transition, finite_step_data


def tracking_math(env):
    math = gmt_mdp.tracking_math(env)
    if not isinstance(math, RecoveryTrackingMath):
        raise RuntimeError("Fall-recovery task must initialize RecoveryTrackingMath before resetting")
    return math


class FlatRecoveryMotionCommand(PassiveMotionCommand):
    """Add fallen starts only to the dedicated fall-recovery task."""

    def __init__(self, cfg, env):
        self.recovery = RecoveryConfig.from_env(env.cfg)
        super().__init__(cfg, env)
        self.recovering = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _reset_frames(self, ids):
        recovery = self.recovery
        if recovery.force:
            recover = torch.ones(len(ids), dtype=torch.bool, device=self.device)
        elif self.cfg.play_mode:
            recover = torch.zeros(len(ids), dtype=torch.bool, device=self.device)
        else:
            recover = torch.rand(len(ids), device=self.device) < recovery.probability
        self.recovering[ids] = recover
        # Select the FINAL frame before retrieving its pose. Upstream read the
        # old pose first, leaving XY inconsistent when the frame moved.
        frames = recovery_start_frames(
            self.time_steps[ids],
            self.motion_lengths[self.motion_indices[ids]],
            recover,
            recovery.grace_steps(self._env.step_dt),
        )
        self.time_steps[ids] = frames
        self.start_bin[ids] = self.return_sampler.bins(self.motion_indices[ids], frames)
        self.start_time_steps[ids] = frames
        self._episode_start_frames[ids] = frames
        return frames

    def _modify_reset_state(self, ids, q, dq, root):
        recover = self.recovering[ids]
        if bool(recover.any()):
            selected = recover.nonzero().flatten()
            kin = self.reference_bank.kinematics
            low, high = kin.q_lo.to(q), kin.q_hi.to(q)
            q[selected] = low + torch.rand(len(selected), q.shape[-1], device=q.device) * (high - low)
            dq[selected] = 0
            root[selected, 3:7] = fallen_orientation(len(selected), device=q.device, dtype=q.dtype)
            root[selected, 7:] = 0
            root[selected, 2] = 0.5
            minimum = kin.collision_min_z(root[selected], q[selected])
            root[selected, 2] += self.recovery.ground_clearance - minimum
        # The parent already applied normal soft/hard clamps. Do not re-clamp
        # fallen hard-limit samples after measuring their collision placement.
        return q, dq, root


def _step_data(env):
    return finite_step_data(env, tracking_math(env), recovery=True)


def fallen(env):
    return _step_data(env)["fallen"]


def capture_reward(env):
    math = tracking_math(env)
    return capture_finite_transition(env, math, finite_step_data(env, math, recovery=True))
