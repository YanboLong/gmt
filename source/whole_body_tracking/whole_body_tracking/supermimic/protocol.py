"""Task selection and physical contracts shared by training, playback and export."""

from copy import deepcopy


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
        from .learning.config import GmtDepthSuperMimicCfg, GmtFallRecoverySuperMimicCfg, GmtSuperMimicCfg
        from .learning.gmt_models import GmtMotionPolicy, GmtTerrainMotionPolicy
        from .mdp.gmt_state import GmtStateLayout, GmtTrackingMath

        if task == GMT_FALL_RECOVERY_TASK:
            from .mdp.recovery import RecoveryTrackingMath

            return GmtFallRecoverySuperMimicCfg, GmtStateLayout, RecoveryTrackingMath, GmtMotionPolicy
        return (
            GmtDepthSuperMimicCfg if task == GMT_DEPTH_TASK else GmtSuperMimicCfg,
            GmtStateLayout,
            GmtTrackingMath,
            GmtTerrainMotionPolicy if task == GMT_DEPTH_TASK else GmtMotionPolicy,
        )
    from .learning.config import DepthSuperMimicCfg, SuperMimicCfg
    from .learning.depth_models import TerrainMotionPolicy
    from .learning.models import MotionPolicy
    from .mdp.state import StateLayout, TrackingMath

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


# 2026-10-30: move invalid instance-level material targets to the assembled
# robot's Geometry scope. The bundled MJCF is unchanged; all 482 numeric arrays
# in the Newton-imported native MuJoCo model compare exactly before/after.
# Accept only this known repair when loading an older checkpoint. Arbitrary
# asset changes and every other robot/observation contract field remain strict.
PASSIVE_MATERIAL_REPAIR_OLD = "795fc043ab4226c770559c0016c6b75c2e4664a997394bc9f73601eb05bf6f51"
PASSIVE_MATERIAL_REPAIR_NEW = "07d170db065fc9da2a14535d68b67c74ad2aa15345d8ccfac50575c32b19fad6"


def asset_hashes_match(current, saved):
    return current == saved or (
        current == PASSIVE_MATERIAL_REPAIR_NEW and saved == PASSIVE_MATERIAL_REPAIR_OLD
    )


def snapshot_nominal_robot(robot, body_names):
    """Read the physical asset before any calibration or dynamics randomization.

    These values cannot be recovered from a randomized training environment:
    the default joint pose also changes at every episode reset. Keep a detached,
    JSON-ready snapshot rather than references into the simulator's buffers.
    """
    import torch

    body_names = list(body_names)
    body_ids = [robot.body_names.index(name) for name in body_names]

    def read(name, *, bodies=False):
        value = getattr(robot.data, name)
        value = value.torch if hasattr(value, "torch") else value
        if bodies:
            value = value[:, body_ids]
        if value.ndim < 2 or value.shape[0] == 0:
            raise ValueError(f"Invalid nominal robot parameter shape: {name}={tuple(value.shape)}")
        nominal = value[:1]
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite nominal robot parameter: {name}")
        if not torch.allclose(value, nominal.expand_as(value), atol=1e-7, rtol=1e-6):
            raise ValueError(f"Nominal robot parameter {name} differs between environments; cache it before DR")
        return nominal[0].detach().cpu().tolist()

    return {
        "schema": 1,
        "joint_names": list(robot.joint_names),
        "body_names": body_names,
        "joint_parameters": {
            name: read(name)
            for name in (
                "default_joint_pos",
                "joint_stiffness",
                "joint_damping",
                "joint_armature",
                "joint_friction_coeff",
                "joint_viscous_friction_coeff",
                "joint_effort_limits",
                "joint_vel_limits",
                "joint_pos_limits",
                "soft_joint_pos_limits",
            )
        },
        "body_parameters": {
            name: read(name, bodies=True) for name in ("body_mass", "body_inertia", "body_com_pose_b")
        },
    }


def nominal_robot_contract(env, body_names):
    """Prefer the pre-DR snapshot; only an unrandomized play env may fall back."""
    cached = getattr(env, "gmt_nominal_robot_contract", None)
    if cached is not None:
        return deepcopy(cached)
    if not env.command_manager.get_term("motion").cfg.play_mode:
        raise RuntimeError("SuperMimic-gmt training requires a nominal robot snapshot captured before DR")
    return snapshot_nominal_robot(env.scene["robot"], body_names)
