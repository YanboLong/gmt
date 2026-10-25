"""Recorded physical randomization for the opt-in SuperMimic-gmt tasks."""

import torch

from whole_body_tracking.robots.a3u import BODY_ORDER
from whole_body_tracking.supermimic.gmt_contract import snapshot_nominal_robot
from whole_body_tracking.supermimic.gmt_randomization import (
    advance_push,
    physical_log_ratios,
    sample_dynamics,
    sample_push_countdown,
)
from whole_body_tracking.supermimic.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.kinematics import A3UKinematics

from . import mdp


def tracking_math(env):
    if not hasattr(env, "supermimic_math"):
        robot = env.scene["robot"]
        # Friction/calibration/dynamics startup callbacks all initialize the math
        # first. Preserve the real baseline before any of them changes the asset.
        env.gmt_nominal_robot_contract = snapshot_nominal_robot(robot, BODY_ORDER)
        command = env.command_manager.get_term("motion")
        limits = mdp.tensor(robot.data.soft_joint_pos_limits)[0]
        env.supermimic_math = GmtTrackingMath(
            GmtStateLayout(len(robot.joint_names), len(command.cfg.body_names)),
            mdp.tensor(robot.data.default_joint_pos)[0],
            limits[:, 0],
            limits[:, 1],
            dt=env.step_dt,
            kinematics=A3UKinematics(robot.joint_names, command.cfg.body_names),
            reward_body_velocity=env.cfg.reward_body_velocity,
        )
    if not isinstance(env.supermimic_math, GmtTrackingMath):
        raise RuntimeError("SuperMimic-gmt must initialize its math before any legacy observation callback")
    return env.supermimic_math


def sim_context(env):
    tracking_math(env)
    return mdp.sim_context(env)


def state_observation(env):
    tracking_math(env)
    return mdp.state_observation(env)


class RecordedFriction(mdp.RecordedFriction):
    def __call__(
        self,
        env,
        env_ids,
        static_friction_range,
        dynamic_friction_range,
        restitution_range,
        num_buckets,
        asset_cfg,
        make_consistent=False,
    ):
        tracking_math(env)
        return super().__call__(
            env,
            env_ids,
            static_friction_range,
            dynamic_friction_range,
            restitution_range,
            num_buckets,
            asset_cfg,
            make_consistent,
        )


def _env_ids(env, env_ids):
    return (
        torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        if env_ids is None
        else torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    )


def calibration_and_com(env, env_ids):
    """Keep the original physical calibration, with the explicit COM slice."""
    robot, math = env.scene["robot"], tracking_math(env)
    ids = _env_ids(env, env_ids)
    offset = torch.empty(len(ids), math.layout.joints, device=env.device).uniform_(-0.01, 0.01)
    mdp.tensor(robot.data.default_joint_pos)[ids] = math.default_q + offset
    env.action_manager.get_term("joint_pos")._offset[ids] = math.default_q + offset
    context = sim_context(env)
    context[ids, 1:30] = offset
    body_ids = torch.tensor([robot.body_names.index("torso_Link")], dtype=torch.int32, device=env.device)
    if not hasattr(env, "supermimic_nominal_com"):
        env.supermimic_nominal_com = mdp.tensor(robot.data.body_com_pose_b).clone()
    com_offset = (2 * torch.rand(len(ids), 3, device=env.device) - 1) * torch.tensor(
        [0.025, 0.05, 0.05], device=env.device
    )
    com = env.supermimic_nominal_com[ids[:, None], body_ids].clone()
    com[..., :3] += com_offset[:, None]
    if "newton" in env.sim.physics_manager.__name__.lower():
        com = com[..., :3]
    robot.set_coms_index(coms=com, body_ids=body_ids, env_ids=ids.to(torch.int32))
    context[ids, 30:33] = com_offset


def _read_dynamics(robot, ids, body_ids):
    data = robot.data
    return {
        "mass": mdp.tensor(data.body_mass)[ids[:, None], body_ids].clone(),
        "inertia": mdp.tensor(data.body_inertia)[ids[:, None], body_ids].clone(),
        "armature": mdp.tensor(data.joint_armature)[ids].clone(),
        "friction": mdp.tensor(data.joint_friction_coeff)[ids].clone(),
        "viscous": mdp.tensor(data.joint_viscous_friction_coeff)[ids].clone(),
    }


def recorded_dynamics(env, env_ids):
    """Write named physical properties, verify readback, and record actual ratios.

    Only the 30 named moving links are randomized. Other rigid links retain
    nominal properties rather than becoming an unobserved dynamics variable.
    """
    context = sim_context(env)
    if not env.cfg.dynamics_randomization:
        return
    robot = env.scene["robot"]
    names = tuple(BODY_ORDER)
    if len(names) != 30 or len(robot.joint_names) != 29:
        raise ValueError("The SuperMimic-gmt context requires 30 named bodies and 29 controlled joints")
    missing = set(names) - set(robot.body_names)
    if missing:
        raise ValueError(f"Robot is missing randomized bodies: {sorted(missing)}")
    body_ids = torch.tensor([robot.body_names.index(name) for name in names], device=env.device, dtype=torch.int32)
    ids = _env_ids(env, env_ids)
    if not hasattr(env, "gmt_nominal_dynamics"):
        env.gmt_nominal_dynamics = _read_dynamics(robot, _env_ids(env, None), body_ids)
        env.gmt_mass_body_names = names
    nominal = {key: value[ids] for key, value in env.gmt_nominal_dynamics.items()}
    requested = sample_dynamics(nominal, names, robot.joint_names, env.cfg.gmt_dynamics)
    write_ids = ids.to(torch.int32)
    robot.set_masses_index(masses=requested["mass"], body_ids=body_ids, env_ids=write_ids)
    robot.set_inertias_index(inertias=requested["inertia"], body_ids=body_ids, env_ids=write_ids)
    robot.write_joint_armature_to_sim_index(armature=requested["armature"], env_ids=write_ids)
    friction_options = dict(joint_friction_coeff=requested["friction"], env_ids=write_ids)
    if bool(nominal["viscous"].abs().any()):
        friction_options["joint_viscous_friction_coeff"] = requested["viscous"]
    robot.write_joint_friction_coefficient_to_sim_index(**friction_options)
    actual = _read_dynamics(robot, ids, body_ids)
    errors = {}
    for name, target in requested.items():
        errors[name] = float((actual[name] - target).abs().max())
        if not torch.allclose(actual[name], target, atol=1e-6, rtol=1e-4):
            raise RuntimeError(f"{name} randomization did not reach the physical asset (max error {errors[name]:g})")
    context[ids, 33:121] = physical_log_ratios(nominal, actual)
    env.gmt_dynamics_readback_error = errors


def reset_push(env, env_ids):
    """Every new episode gets the same 3–5 s countdown used in imagination."""
    ids = _env_ids(env, env_ids)
    if not hasattr(env, "gmt_push_countdown"):
        env.gmt_push_countdown = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    if env.cfg.push_enabled:
        env.gmt_push_countdown[ids] = sample_push_countdown(
            len(ids), env.device, dt=env.step_dt, interval_s=env.cfg.push_interval_s
        )
    else:
        env.gmt_push_countdown[ids] = 0


def apply_physical_push(env, state):
    """Apply a root-link world velocity kick before the manager physics step."""
    if not hasattr(env, "gmt_push_countdown"):
        reset_push(env, None)
    countdown = env.gmt_push_countdown.clone()
    if not env.cfg.push_enabled:
        return state.new_zeros(env.num_envs, 6), countdown
    push, next_countdown = advance_push(
        countdown, velocity=env.cfg.push_velocity, dt=env.step_dt, interval_s=env.cfg.push_interval_s
    )
    env.gmt_push_countdown.copy_(next_countdown)
    ids = (countdown <= 1).nonzero().flatten()
    if ids.numel():
        robot = env.scene["robot"]
        root = tracking_math(env).layout.unpack(state)[2]
        requested = root[ids, 7:] + push[ids]
        robot.write_root_link_velocity_to_sim_index(root_velocity=requested, env_ids=ids.to(torch.int32))
        if not getattr(env, "gmt_push_readback_verified", False):
            actual = mdp.tensor(robot.data.root_link_vel_w)[ids]
            error = float((actual - requested).abs().max())
            if not torch.allclose(actual, requested, atol=2e-5, rtol=1e-4):
                raise RuntimeError(f"Root velocity push readback mismatch: {error:g}")
            env.gmt_push_readback_error = error
            env.gmt_push_readback_verified = True
    return push, countdown
