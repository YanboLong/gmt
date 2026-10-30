"""Terrain environment transition capture with targets shared by all MDP heads."""

import torch
from isaaclab.envs import ManagerBasedRLEnv

from . import mdp, terrain_mdp
from .env import SuperMimicEnv


def next_reference(env):
    command = env.command_manager.get_term("motion")
    reference, _ = command.target_reference(command.motion_indices, command.time_steps + 1, 1)
    return reference[:, 0]


def fallen(env):
    if getattr(getattr(env, "cfg", None), "passive_foot", False):
        from .passive_mdp import finite_step_data

        return finite_step_data(env, mdp.tracking_math(env), reference=next_reference(env))["fallen"]
    return mdp.tracking_math(env).terminated(mdp.state_observation(env), next_reference(env))


def out_of_terrain(env):
    """Truncate before robot or reference leaves its tile; do not label a fall."""
    command = env.command_manager.get_term("motion")
    current = mdp.tracking_math(env).layout.unpack(mdp.state_observation(env))[2]
    reference, _ = command.raw_reference(command.motion_indices, command.time_steps + 1, 1)
    target = command.reference_bank.layout.unpack(reference[:, 0])[2]
    terrain = terrain_mdp.terrain_map(env)
    ids = terrain_mdp.current_terrain_ids(env)
    margin = env.cfg.terrain_boundary_margin
    return terrain.outside_bounds(current[:, :2], ids, margin=margin) | terrain.outside_bounds(
        target[:, :2], ids, margin=margin
    )


def capture_reward(env):
    if getattr(getattr(env, "cfg", None), "passive_foot", False):
        from .passive_mdp import capture_finite_transition, finite_step_data

        math = mdp.tracking_math(env)
        data = finite_step_data(env, math, reference=next_reference(env))
        reward = capture_finite_transition(env, math, data)
        transition = env.supermimic_transition
        command = env.command_manager.get_term("motion")
        command.record_terrain_episode(
            transition["next_state"], env.supermimic_termination_reasons,
            transition["terminated"], transition["truncated"],
        )
        env.supermimic_terrain_metrics = {
            name: value.detach().clone() for name, value in command.terrain_target_metrics.items()
        }
        return reward
    start = env.supermimic_transition
    next_state = mdp.state_observation(env).clone()
    action = env.action_manager.action.clone()
    math, reference = mdp.tracking_math(env), next_reference(env)
    diagnostics = {}
    terms = math.reward_terms(start["state"], action, next_state, reference, start["context"], diagnostics=diagnostics)
    env.supermimic_tracking_metrics = {name: value.detach().clone() for name, value in diagnostics.items()}
    reasons = {name: env.termination_manager.get_term(name).clone() for name in env.termination_manager.active_terms}
    if "fallen" in reasons:
        errors = math.termination_features(next_state, reference).abs()
        reasons.update(
            root_height=reasons["fallen"] & (errors[:, 0] > 0.25), root_tilt=reasons["fallen"] & (errors[:, 1] > 0.8)
        )
    env.supermimic_termination_reasons = reasons
    reward = sum(terms.values())
    env.supermimic_reward_terms = {name: value.detach().clone() for name, value in terms.items()}
    start.update(
        next_state=next_state,
        action=action,
        reward=reward.clone(),
        terminated=env.termination_manager.terminated.clone(),
        truncated=env.termination_manager.time_outs.clone(),
    )
    command = env.command_manager.get_term("motion")
    command.record_return(reward)
    command.record_terrain_episode(next_state, reasons, start["terminated"], start["truncated"])
    env.supermimic_terrain_metrics = {
        name: value.detach().clone() for name, value in command.terrain_target_metrics.items()
    }
    return reward / env.step_dt


class DepthEnv(SuperMimicEnv):
    """Capture physical transitions before automatic reset or tile curriculum."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        # gym.make is called inside launch_simulation. Resolving the actual
        # rigid torso here supports custom USD hierarchies without importing
        # pxr while task configs are loaded before Kit/PhysX initialization.
        cfg.configure_depth_camera(resolve_mount=True)
        super().__init__(cfg, render_mode=render_mode, **kwargs)

    def step(self, action):
        if getattr(getattr(self, "cfg", None), "passive_foot", False):
            self.supermimic_action_valid = torch.isfinite(action).all(-1)
            action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        elif not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite SuperMimic depth action")
        command = self.command_manager.get_term("motion")
        command.fresh_reset.zero_()
        self.supermimic_transition = dict(
            state=mdp.state_observation(self).clone(),
            context=mdp.sim_context(self).clone(),
            motion=command.motion_indices.clone(),
            frame=command.time_steps.clone(),
        )
        # These identities belong to the PRE-reset transition. Read neither the
        # new tile nor new clip origin after ManagerBasedRLEnv auto-reset.
        self.supermimic_terrain_transition = {
            "terrain_id": terrain_mdp.current_terrain_ids(self).clone(),
            "reference_origin": command.reference_origin.clone(),
        }
        result = ManagerBasedRLEnv.step(self, action)
        if "next_state" not in self.supermimic_transition:
            raise RuntimeError("Depth capture_reward must run before auto-reset")
        transition = self.supermimic_transition
        external = (result[2] | result[3]) & ~(transition["terminated"] | transition["truncated"])
        self.supermimic_termination_reasons["external_reset"] = external.clone()
        transition["truncated"] |= result[3] | (result[2] & ~transition["terminated"])
        return result
