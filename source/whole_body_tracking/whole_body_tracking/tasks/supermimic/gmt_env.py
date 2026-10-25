"""Opt-in GMT observations and recorded disturbances for both SuperMimic scenes."""

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from . import gmt_mdp, terrain_mdp
from .depth_env import DepthEnv
from .env import SuperMimicEnv


def validate_gmt_physics(cfg):
    """Reject unsupported backend overrides after the task presets resolve."""
    physics = cfg.sim.physics
    if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MJWarpSolverCfg):
        raise ValueError("SuperMimic-gmt requires the Newton MuJoCo-Warp backend")
    if (
        not physics.solver_cfg.use_mujoco_contacts
        or physics.collision_cfg is not None
        or physics.num_substeps != 1
        or abs(cfg.sim.dt - 0.005) > 1e-10
        or cfg.decimation != 4
    ):
        raise ValueError(
            "SuperMimic-gmt requires MuJoCo contacts, collision_cfg=None, "
            "Newton num_substeps=1, sim.dt=0.005 and decimation=4 (four 5 ms steps)"
        )


class _RecordedPushStep:
    """Preserve pre-kick transitions without modifying the original task classes."""

    def __init__(self, cfg, *args, **kwargs):
        validate_gmt_physics(cfg)
        super().__init__(cfg, *args, **kwargs)

    def step(self, action):
        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite SuperMimic-gmt action")
        command = self.command_manager.get_term("motion")
        command.fresh_reset.zero_()
        state = gmt_mdp.state_observation(self).clone()
        self.supermimic_transition = dict(
            state=state,
            context=gmt_mdp.sim_context(self).clone(),
            motion=command.motion_indices.clone(),
            frame=command.time_steps.clone(),
        )
        if hasattr(command, "reference_origin"):
            self.supermimic_terrain_transition = {
                "terrain_id": terrain_mdp.current_terrain_ids(self).clone(),
                "reference_origin": command.reference_origin.clone(),
            }
        push, countdown = gmt_mdp.apply_physical_push(self, state)
        self.supermimic_transition.update(push=push, push_countdown=countdown)
        # Calling the manager directly prevents the original flat/depth step
        # from recapturing a post-push state and discarding these extra fields.
        result = ManagerBasedRLEnv.step(self, action)
        transition = self.supermimic_transition
        if "next_state" not in transition:
            raise RuntimeError("SuperMimic-gmt capture_reward must execute before automatic reset")
        external = (result[2] | result[3]) & ~(transition["terminated"] | transition["truncated"])
        self.supermimic_termination_reasons["external_reset"] = external.clone()
        transition["truncated"] |= result[3] | (result[2] & ~transition["terminated"])
        return result


class GmtSuperMimicEnv(_RecordedPushStep, SuperMimicEnv):
    pass


class GmtDepthEnv(_RecordedPushStep, DepthEnv):
    pass
