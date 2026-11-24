"""A3U tracking with the common native passive-foot physics contract."""

from isaaclab.envs import ManagerBasedRLEnv

from .presets import validate_a3u_physics


class A3UTrackingEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, *args, **kwargs):
        validate_a3u_physics(cfg)
        super().__init__(cfg, *args, **kwargs)

    def step(self, action):
        motion = self.command_manager.get_term("motion")
        snapshot = motion.sampling_step_snapshot() if hasattr(motion, "sampling_step_snapshot") else None
        result = super().step(action)
        if snapshot is not None:
            # ManagerBasedRLEnv already reset/reassigned failed rows. Attribute
            # visits and failures to the reference actually used for this step.
            motion.record_sampling_step(snapshot, result[2])
        return result
