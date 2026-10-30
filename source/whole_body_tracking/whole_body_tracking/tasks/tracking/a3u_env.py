"""A3U tracking with the common native passive-foot physics contract."""

from isaaclab.envs import ManagerBasedRLEnv

from .presets import validate_a3u_physics


class A3UTrackingEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, *args, **kwargs):
        validate_a3u_physics(cfg)
        super().__init__(cfg, *args, **kwargs)
