"""Isolated environment with a transition record captured before automatic reset."""

import torch
from isaaclab.envs import ManagerBasedRLEnv

from . import mdp


class SuperMimicEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, *args, **kwargs):
        if getattr(cfg, "passive_foot", False):
            from whole_body_tracking.tasks.tracking.presets import validate_a3u_physics

            validate_a3u_physics(cfg)
        super().__init__(cfg, *args, **kwargs)

    def step(self, action):
        if getattr(getattr(self, "cfg", None), "passive_foot", False):
            self.supermimic_action_valid = torch.isfinite(action).all(-1)
            action = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        elif not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite SuperMimic action")
        cmd = self.command_manager.get_term("motion")
        cmd.fresh_reset.zero_()  # external reset already occurred before this physics step
        self.supermimic_transition = dict(
            state=mdp.state_observation(self).clone(),
            context=mdp.sim_context(self).clone(),
            motion=cmd.motion_indices.clone(),
            frame=cmd.time_steps.clone(),
        )
        result = super().step(action)
        if "next_state" not in self.supermimic_transition:
            raise RuntimeError("SuperMimic capture_reward must run before auto-reset")
        # GUI resets happen after the reward callback. Mark a replay boundary while
        # retaining the physical-failure label captured before that manual reset.
        transition = self.supermimic_transition
        external = (result[2] | result[3]) & ~(transition["terminated"] | transition["truncated"])
        self.supermimic_termination_reasons["external_reset"] = external.clone()
        transition["truncated"] |= result[3] | (result[2] & ~transition["terminated"])
        return result
