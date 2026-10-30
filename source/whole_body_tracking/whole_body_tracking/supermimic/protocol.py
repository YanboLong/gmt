"""Explicit task-to-policy selection shared by training, playback and export."""

FLAT_TASK = "Tracking-Flat-A3U-SuperMimic-v0"
DEPTH_TASK = "Tracking-Terrain-A3U-SuperMimic-v0"
GMT_FLAT_TASK = "Tracking-Flat-A3U-SuperMimic-gmt-v0"
GMT_DEPTH_TASK = "Tracking-Terrain-A3U-SuperMimic-gmt-v0"
GMT_FALL_RECOVERY_TASK = "Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0"
GMT_TASKS = (GMT_FLAT_TASK, GMT_DEPTH_TASK, GMT_FALL_RECOVERY_TASK)
FLAT_TASKS = (FLAT_TASK, GMT_FLAT_TASK, GMT_FALL_RECOVERY_TASK)
TASKS = (FLAT_TASK, DEPTH_TASK, *GMT_TASKS)


def policy_types(task):
    if task not in TASKS:
        raise ValueError(f"Unsupported SuperMimic task: {task}")
    if task in GMT_TASKS:
        from .gmt_config import GmtDepthSuperMimicCfg, GmtFallRecoverySuperMimicCfg, GmtSuperMimicCfg
        from .gmt_models import GmtMotionPolicy, GmtTerrainMotionPolicy
        from .gmt_state import GmtStateLayout, GmtTrackingMath

        if task == GMT_FALL_RECOVERY_TASK:
            from .recovery import RecoveryTrackingMath

            return GmtFallRecoverySuperMimicCfg, GmtStateLayout, RecoveryTrackingMath, GmtMotionPolicy
        return (
            GmtDepthSuperMimicCfg if task == GMT_DEPTH_TASK else GmtSuperMimicCfg,
            GmtStateLayout,
            GmtTrackingMath,
            GmtTerrainMotionPolicy if task == GMT_DEPTH_TASK else GmtMotionPolicy,
        )
    from .config import SuperMimicCfg
    from .depth_config import DepthSuperMimicCfg
    from .depth_models import TerrainMotionPolicy
    from .models import MotionPolicy
    from .state import StateLayout, TrackingMath

    return (
        DepthSuperMimicCfg if task == DEPTH_TASK else SuperMimicCfg,
        StateLayout,
        TrackingMath,
        TerrainMotionPolicy if task == DEPTH_TASK else MotionPolicy,
    )


def actor_goal(math, state, reference_window):
    """Callers supply K+1 frames; GMT commands use t..t+K-1, legacy t+1..t+K."""
    if hasattr(math, "actor_goal"):
        return math.actor_goal(state, reference_window[..., :-1, :])
    return math.goal(reference_window[..., 0, :], reference_window[..., 1:, :])
