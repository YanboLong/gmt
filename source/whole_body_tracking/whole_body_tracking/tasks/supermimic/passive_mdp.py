"""Passive-foot reset and finite-transition capture shared by A3U trackers."""

import torch

from whole_body_tracking.supermimic.geometry import quat_exp, quat_mul
from whole_body_tracking.supermimic.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.passive_kinematics import PassiveA3UKinematics

from . import gmt_mdp, mdp


def tracking_math(env):
    math = gmt_mdp.tracking_math(env)
    if not isinstance(math, GmtTrackingMath) or hasattr(math, "recovery"):
        raise RuntimeError("Ordinary passive-foot tracking requires GmtTrackingMath without recovery")
    return math


class PassiveMotionCommand(mdp.SuperMimicMotionCommand):
    """Reference-pose resets with 29 active controls and four relaxed spring joints."""

    def _reference_layout_and_kinematics(self):
        return (
            GmtStateLayout(len(self.robot.joint_names), len(self.cfg.body_names), active_joints=29, mass_bodies=34),
            PassiveA3UKinematics(self.robot.joint_names, self.cfg.body_names),
        )

    def _reset_frames(self, ids):
        return self.time_steps[ids]

    def _reference_reset_state(self, ids, frames):
        self._refresh_motion_cache(ids)
        reference, _ = self.reference_bank.frames(self.motion_indices[ids], frames, 1)
        q, dq, root, _ = self.reference_bank.layout.unpack(reference[:, 0])
        q, dq, root = q.clone(), dq.clone(), root.clone()
        active = self.reference_bank.layout.active_joints
        if not self.cfg.play_mode:

            def noise(ranges, keys):
                bounds = q.new_tensor([ranges.get(key, (0.0, 0.0)) for key in keys])
                return bounds[:, 0] + torch.rand(len(ids), len(keys), device=q.device) * (bounds[:, 1] - bounds[:, 0])

            root[:, :3] += noise(self.cfg.pose_range, ("x", "y", "z"))
            root[:, 3:7] = quat_mul(quat_exp(noise(self.cfg.pose_range, ("roll", "pitch", "yaw"))), root[:, 3:7])
            root[:, 7:] += noise(self.cfg.velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"))
            q[:, :active] += torch.empty_like(q[:, :active]).uniform_(*self.cfg.joint_position_range)
            gmt_mdp.reset_calibration(self._env, ids)
        limits = mdp.tensor(
            self.robot.data.joint_pos_limits if self.cfg.reset_hard_limits else self.robot.data.soft_joint_pos_limits
        )[ids]
        q = q.clamp(limits[..., 0], limits[..., 1])
        # Reference data and commanded motors cover only the active prefix.
        q[:, active:], dq[:, active:] = 0, 0
        return q, dq, root

    def _modify_reset_state(self, ids, q, dq, root):
        return q, dq, root

    def _resample_normal_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if not ids.numel():
            return
        # Subclasses select any changed reference frame before reading its pose.
        frames = self._reset_frames(ids)
        q, dq, root = self._reference_reset_state(ids, frames)
        q, dq, root = self._modify_reset_state(ids, q, dq, root)
        root = self.reference_bank.kinematics.root_to_com(root)
        root[:, :3] += self._env_origins[ids]
        self.robot.write_joint_state_to_sim(q, dq, env_ids=ids)
        self.robot.write_root_state_to_sim(root, env_ids=ids)


def _finite_rows(*values):
    result = torch.ones(len(values[0]), dtype=torch.bool, device=values[0].device)
    for value in values:
        result &= torch.isfinite(value).reshape(len(value), -1).all(-1)
    return result


def _clean(value, valid):
    value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.where(valid.reshape(-1, *([1] * (value.ndim - 1))), value, torch.zeros_like(value))


@torch.no_grad()
def finite_step_data(env, math, *, recovery=False, reference=None):
    """Share finite capture; ordinary tracking never reads recovery episode fields."""
    start = env.supermimic_transition
    if getattr(env, "_passive_capture_start", None) is start:
        if env._passive_capture_recovery != recovery:
            raise RuntimeError("One transition cannot mix ordinary and recovery reward callbacks")
        return env._passive_capture_data
    state = mdp.state_observation(env).clone()
    if reference is None:
        reference = mdp.next_reference(env)
    action = env.action_manager.action.clone()
    diagnostics = {}
    options = {"recovering": start["recovering"]} if recovery else {}
    terms = math.reward_terms(
        start["state"], action, state, reference, start["context"], diagnostics=diagnostics, **options
    )
    reward = sum(terms.values())
    valid = _finite_rows(start["state"], state, action, reference, reward, *terms.values(), *diagnostics.values())
    if hasattr(env, "supermimic_action_valid"):
        valid &= env.supermimic_action_valid
    errors = math.termination_features(state, reference).abs()
    height, tilt = errors[:, 0] > 0.25, errors[:, 1] > 0.8
    if recovery:
        recovery_height, recovery_tilt = math.absolute_fall_components(state)
        active_recovery = start["recovering"] & (start["episode_step"] >= math.recovery_steps)
        height = torch.where(start["recovering"], active_recovery & recovery_height, height)
        tilt = torch.where(start["recovering"], active_recovery & recovery_tilt, tilt)
    height, tilt = height & valid, tilt & valid
    data = dict(
        state=state,
        action=action,
        reward=_clean(reward, valid),
        terms={key: _clean(value, valid) for key, value in terms.items()},
        diagnostics={key: _clean(value, valid) for key, value in diagnostics.items()},
        valid=valid,
        root_height=height,
        root_tilt=tilt,
        fallen=height | tilt | ~valid,
    )
    if recovery:
        data.update(recovery_height=height & start["recovering"], recovery_tilt=tilt & start["recovering"])
    env._passive_capture_start = start
    env._passive_capture_data = data
    env._passive_capture_recovery = recovery
    return data


def capture_finite_transition(env, math, data):
    """Finite placeholders carry physics_valid=False, excluding them from world fitting."""
    start, valid = env.supermimic_transition, data["valid"]
    initial = torch.nan_to_num(start["state"], nan=0.0, posinf=0.0, neginf=0.0)
    action = torch.nan_to_num(data["action"], nan=0.0, posinf=0.0, neginf=0.0)
    next_state = torch.where(valid[:, None], data["state"], initial).clone()
    next_state[:, math.layout.physical_dim:] = action
    start["state"] = initial
    reasons = {name: env.termination_manager.get_term(name).clone() for name in env.termination_manager.active_terms}
    reasons.update(root_height=data["root_height"], root_tilt=data["root_tilt"], physics_invalid=~valid)
    for key in ("recovery_height", "recovery_tilt"):
        if key in data:
            reasons[key] = data[key]
    env.supermimic_termination_reasons = reasons
    env.supermimic_tracking_metrics = {name: value.detach().clone() for name, value in data["diagnostics"].items()}
    env.supermimic_reward_terms = {name: value.detach().clone() for name, value in data["terms"].items()}
    start.update(
        next_state=next_state,
        action=action,
        reward=data["reward"].clone(),
        physics_valid=valid.clone(),
        terminated=env.termination_manager.terminated.clone() | ~valid,
        truncated=env.termination_manager.time_outs.clone(),
    )
    env.command_manager.get_term("motion").record_return(data["reward"])
    return data["reward"] / env.step_dt


def fallen(env):
    return finite_step_data(env, tracking_math(env))["fallen"]


def capture_reward(env):
    math = tracking_math(env)
    return capture_finite_transition(env, math, finite_step_data(env, math))
