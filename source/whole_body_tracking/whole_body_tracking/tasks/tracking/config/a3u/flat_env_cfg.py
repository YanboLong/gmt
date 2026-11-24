"""Gym entry re-exports the standalone A3U tracking config."""
from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import A3UFlatEnvCfg
from isaaclab.utils import configclass
from whole_body_tracking.tasks.tracking.mdp.pooled_commands import PooledMotionCommandCfg


@configclass
class A3UFlatSonicV1EnvCfg(A3UFlatEnvCfg):
    """Same A3U physics/MDP as v0, with an S0-style bounded motion bank."""

    def __post_init__(self):
        super().__post_init__()
        # Copy field values (not to_dict(): it stringifies callable/class values).
        import copy
        import dataclasses

        original = self.commands.motion
        self.commands.motion = PooledMotionCommandCfg(**{
            field.name: copy.deepcopy(getattr(original, field.name))
            for field in dataclasses.fields(original) if field.name != "class_type"
        })
        self.commands.motion.adaptive_random_start_within_bin = True


__all__ = ["A3UFlatEnvCfg", "A3UFlatSonicV1EnvCfg"]
