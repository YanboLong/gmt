from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_error_magnitude, quat_inv

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def _body_pos_w_with_offsets(
    pos_w: torch.Tensor,
    quat_w: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Apply body-local offsets. ``pos_w``/``quat_w``: (E, N, 3/4); ``offsets``: (N, 3)."""
    off = offsets.unsqueeze(0).expand(pos_w.shape[0], -1, -1)
    return pos_w + quat_apply(quat_w, off)


def _motion_body_row_indices(command: MotionCommand, body_names_in_order: list[str]) -> torch.Tensor:
    """将 ``MotionCommand.cfg.body_names`` 中的 link 名映射为 ``body_*_w`` 张量的行下标（顺序与 ``body_names_in_order`` 一致）。"""
    name_to_i = {n: i for i, n in enumerate(command.cfg.body_names)}
    missing = [n for n in body_names_in_order if n not in name_to_i]
    if missing:
        raise ValueError(
            f"foot_sliding_penalty: motion reference bodies {missing} not in MotionCommand.cfg.body_names: "
            f"{command.cfg.body_names}"
        )
    return torch.tensor([name_to_i[n] for n in body_names_in_order], dtype=torch.long, device=command.device)


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def anchor_height_error_penalty(
    env: ManagerBasedRLEnv,
    command_name: str = "motion",
) -> torch.Tensor:
    """锚点高度误差惩罚：|anchor_z - robot_anchor_z|²，抑制骨盆/躯干参考点垂直方向跟踪误差。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    error_z = command.anchor_pos_w[:, 2] - command.robot_anchor_pos_w[:, 2]
    return torch.square(error_z)

def motion_base_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.body_quat_w[:, 0], command.robot_body_quat_w[:, 0]) ** 2
    return torch.exp(-error / std**2)

def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)

def motion_global_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error_pos = command.body_pos_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]
    error_pos[:, :, 2] *= 3
    error = torch.sum(
        torch.square(error_pos), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None, penalty_factor: float = 0.1
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2) - penalty_factor * error.mean(-1)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None, penalty_factor: float = 0.1
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2) - penalty_factor * error.mean(-1)


def tracking_local_vr_5point_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str],
    body_offsets: list[list[float]],
) -> torch.Tensor:
    """Anchor 局部系下多点位置跟踪奖励（gear_sonic ``tracking_local_vr_5point_error`` 对齐）。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    row_i = _motion_body_row_indices(command, body_names)
    offsets = torch.tensor(body_offsets, dtype=torch.float32, device=command.device)
    ref_pos_w = _body_pos_w_with_offsets(command.body_pos_w[:, row_i], command.body_quat_w[:, row_i], offsets)
    robot_idx = torch.tensor(
        [command.robot.body_names.index(n) for n in body_names],
        dtype=torch.long,
        device=command.device,
    )
    robot_pos_w = _body_pos_w_with_offsets(
        command.robot.data.body_pos_w.torch[:, robot_idx],
        command.robot.data.body_quat_w.torch[:, robot_idx],
        offsets,
    )
    num_pts = len(body_names)
    ref_local = quat_apply(
        quat_inv(command.anchor_quat_w[:, None, :].expand(-1, num_pts, -1)),
        ref_pos_w - command.anchor_pos_w[:, None, :],
    )
    robot_local = quat_apply(
        quat_inv(command.robot_anchor_quat_w[:, None, :].expand(-1, num_pts, -1)),
        robot_pos_w - command.robot_anchor_pos_w[:, None, :],
    )
    error = torch.sum(torch.square(robot_local - ref_local), dim=-1)
    return torch.exp(-error.mean(-1) / std**2)


def anti_shake_ang_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 1.5,
    body_names: list[str] | None = None,
) -> torch.Tensor:
    """惩罚腕/头等小 link 角速度超阈值的抖动（带 deadzone）。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    ang_vel = command.robot_body_ang_vel_w[:, body_indexes]
    speed = torch.linalg.norm(ang_vel, dim=-1)
    excess = torch.relu(speed - threshold)
    return (excess * excess).mean(dim=-1)


def motion_joint_position_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """参考与当前机器人关节位置误差的指数奖励。

    ``asset_cfg`` 为 ``None`` 时与原先一致：对所有关节求平方和。
    若传入 ``SceneEntityCfg(..., joint_names=[...])``，则只对匹配关节求
    ``Σ (q_ref - q)^2``（与 MotionCommand 缓存的 ``joint_pos`` 顺序一致）。
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    ref = command.joint_pos
    cur = command.robot_joint_pos
    if asset_cfg is not None:
        j_ids = asset_cfg.joint_ids
        if j_ids != slice(None):
            ref = ref[:, j_ids]
            cur = cur[:, j_ids]
    error = torch.sum(torch.square(ref - cur), dim=-1)
    return torch.exp(-error / std**2)

def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time.torch[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward


def foot_sliding_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_forces",
        body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
    ),
    contact_threshold: float = 10.0,
    command_name: str = "motion",
    motion_ref_link_lin_vel_xy_threshold: float | None = None,
    motion_ref_link_body_names: list[str] | None = ["left_ankle_roll_link", "right_ankle_roll_link"],
) -> torch.Tensor:
    """脚掌滑动惩罚：接触地面时 penalize 水平速度，抑制打滑。

    当脚掌接触力 > threshold 时认为着地，此时脚掌应有零水平速度。
    penalty = Σ (in_contact × ||vel_xy||²)

    若 ``motion_ref_link_lin_vel_xy_threshold`` 不为 ``None``：仅当参考 motion 中
    对应 ``ankle_roll_link``（或其它指定 link）在世界系下水平线速度模
    ``||v_xy||`` 小于该阈值（m/s）时，该脚的滑动项才计入，避免参考里脚本身在
    平面内快速扫过时仍强行惩罚仿真脚的水平速度。

    ``motion_ref_link_body_names`` 为 ``None`` 时默认
    ``["left_ankle_roll_link", "right_ankle_roll_link"]``，顺序须与左右脚掌
    在 ``asset_cfg`` / ``sensor_cfg`` 中的列顺序一致。
    """
    from isaaclab.assets import Articulation

    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # 脚掌世界系线速度 (num_envs, num_feet, 3)
    foot_vel_w = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :]
    vel_xy_sq = torch.sum(torch.square(foot_vel_w[:, :, :2]), dim=-1)  # (num_envs, num_feet)
    # 接触判断：接触力 > threshold 为着地
    net_forces = contact_sensor.data.net_normal_forces_w_history.torch[:, 0, sensor_cfg.body_ids, :]
    in_contact = torch.norm(net_forces, dim=-1) > contact_threshold  # (num_envs, num_feet)
    penalty_per_foot = in_contact.float() * vel_xy_sq
    if motion_ref_link_lin_vel_xy_threshold is not None:
        command: MotionCommand = env.command_manager.get_term(command_name)
        link_names = motion_ref_link_body_names or ["left_ankle_roll_link", "right_ankle_roll_link"]
        row_i = _motion_body_row_indices(command, link_names)
        ref_v_xy = command.body_lin_vel_w[:, row_i, :2]  # (num_envs, num_feet, 2)
        ref_xy_speed = torch.norm(ref_v_xy, dim=-1)
        motion_gate = (ref_xy_speed < motion_ref_link_lin_vel_xy_threshold).float()
        penalty_per_foot = penalty_per_foot * motion_gate
    penalty = torch.sum(penalty_per_foot, dim=-1)  # (num_envs,)
    return penalty


def energy_consumption(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """瞬时机械功率之和：``Σ |τ · q̇|``。权重取负。"""
    from isaaclab.assets import Articulation

    asset: Articulation = env.scene[asset_cfg.name]
    tau = asset.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.abs(tau * vel).sum(dim=-1)


def knee_negative_power_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=[".*_knee_joint"]),
    deadband: float = 150.0,
    power_norm: float = 500.0,
) -> torch.Tensor:
    """膝关节负功率惩罚：抑制过大再生制动，保护电机。

    论文公式 (18)-(19):
        P̃_j = max(0, -P_j - deadband),  P_j = τ_j · q̇_j
        c_knee = Σ_{j∈J_knee} (P̃_j / power_norm)²

    weight=-10 时对应论文 r_knee = -10 * c_knee
    """
    from isaaclab.assets import Articulation

    asset: Articulation = env.scene[asset_cfg.name]
    tau = asset.actuators.applied_effort.torch[:, asset_cfg.joint_ids]  # (num_envs, num_knees)
    vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]  # (num_envs, num_knees)
    P = tau * vel  # 瞬时机械功率 (W)
    P_tilde = torch.clamp(-P - deadband, min=0.0)  # 超出死区的负功率
    c_knee = torch.sum(torch.square(P_tilde / power_norm), dim=-1)  # (num_envs,)
    return c_knee


def joint_action_rate_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    action_term_name: str = "joint_pos",
) -> torch.Tensor:
    """Penalize action rate of change on a subset of joints (L2 squared).

    Maps ``asset_cfg.joint_ids`` to columns in the specified action term.
    """
    action_term = env.action_manager.get_term(action_term_name)
    term_joint_ids = action_term._joint_ids
    if isinstance(term_joint_ids, slice):
        term_joint_id_list = list(range(env.scene[asset_cfg.name].num_joints))
    else:
        term_joint_id_list = list(term_joint_ids)

    target_joint_ids = asset_cfg.joint_ids
    if isinstance(target_joint_ids, slice):
        target_joint_id_list = term_joint_id_list
    else:
        target_joint_id_list = list(target_joint_ids)

    joint_to_local_idx = {jid: idx for idx, jid in enumerate(term_joint_id_list)}
    local_indices = [joint_to_local_idx[jid] for jid in target_joint_id_list]

    action_start = 0
    for name in env.action_manager.active_terms:
        if name == action_term_name:
            break
        action_start += env.action_manager.get_term(name).action_dim

    cols = [action_start + idx for idx in local_indices]
    action = env.action_manager.action[:, cols]
    prev_action = env.action_manager.prev_action[:, cols]
    return torch.sum(torch.square(action - prev_action), dim=1)


_LPF_ACTION_STATE: dict[int, torch.Tensor] = {}


def action_high_freq_l2(
    env: ManagerBasedRLEnv,
    cutoff_hz: float = 5.0,
) -> torch.Tensor:
    """惩罚动作中的高频分量：``||a_t - LPF(a_t)||²``。

    LPF 为单极 EMA 一阶低通：``y_t = (1-α)·y_{t-1} + α·a_t``，``α = dt/(RC+dt)``，
    ``RC = 1/(2π·fc)``。把 fc 设在关节运动主频之上（人形通常 < 3Hz），即可让
    ``a - LPF(a)`` 主要捕获 chatter / 高频抖。

    与 ``action_rate_l2`` 的区别：rate L2 只看相邻两步差分，等效一个 6dB/oct 高通；
    本项是 ``a - LPF(a)``，频域上是更陡的高通（阻带衰减更大），对真机相关的 ~5Hz 以上
    抖动更敏感，同时几乎不限制 < 1Hz 的主指令幅度。
    """
    a = env.action_manager.action

    ctrl_dt = float(getattr(env, "step_dt", env.cfg.sim.dt * env.cfg.decimation))
    rc = 1.0 / (2.0 * math.pi * max(float(cutoff_hz), 1e-6))
    alpha = ctrl_dt / (rc + ctrl_dt)

    key = id(env)
    state = _LPF_ACTION_STATE.get(key)
    if state is None or state.shape != a.shape or state.device != a.device:
        state = a.detach().clone()
        _LPF_ACTION_STATE[key] = state

    if hasattr(env, "episode_length_buf"):
        reset_mask = env.episode_length_buf == 0
        if reset_mask.any():
            state[reset_mask] = a[reset_mask].detach()

    state.mul_(1.0 - alpha).add_(a.detach(), alpha=alpha)

    return torch.sum(torch.square(a - state), dim=1)
