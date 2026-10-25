"""Nominal physical parameters shared by GMT training and inference contracts."""

from copy import deepcopy

import torch


def snapshot_nominal_robot(robot, body_names):
    """Read the physical asset before any calibration or dynamics randomization.

    These values cannot be recovered from a randomized training environment:
    the default joint pose also changes at every episode reset. Keep a detached,
    JSON-ready snapshot rather than references into the simulator's buffers.
    """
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
