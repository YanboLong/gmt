from __future__ import annotations

import math

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.buffers import CircularBuffer, DelayBuffer
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets.articulation.articulation import math_utils
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_inv,
    quat_mul,
    subtract_frame_transforms,
    yaw_quat,
)

# 导入必要的函数（这些函数来自 isaaclab.envs.mdp）
from isaaclab.envs.mdp import (
    generated_commands,
    base_ang_vel,
    projected_gravity,
    joint_pos_rel,
    joint_vel_rel,
    last_action,
)

import isaaclab.envs.mdp as mdp

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# 全局buffer字典，key为env的唯一标识
_proprioception_buffers: dict[int, CircularBuffer] = {}

_WAIST_PARALLEL_JOINT_NAMES = ("waist_roll_joint", "torso_pitch_joint")
# key=id(env) -> {joint_ids, x_prev, y_prev}
_waist_hf_noise_state: dict[int, dict[str, torch.Tensor]] = {}


def _add_waist_parallel_joint_vel_hf_noise(
    env: ManagerBasedEnv,
    joint_vel: torch.Tensor,
    cutoff_hz: float = 4.0,
    amplitude: float = 0.5,
) -> torch.Tensor:
    """对 waist_roll / torso_pitch 的 joint_vel 叠加一阶高通随机噪声 (fc≈cutoff_hz)。

    白噪声经高通后主要能量在 cutoff 以上，模拟并联腰在真机上的高频测速抖动，
    促使策略不依赖 waist 关节速度中的低频/中频成分。
    """
    env_key = id(env)
    device = env.device
    num_envs = env.num_envs
    n_waist = len(_WAIST_PARALLEL_JOINT_NAMES)

    if env_key not in _waist_hf_noise_state:
        robot = env.scene["robot"]
        joint_ids = torch.tensor(
            [robot.joint_names.index(name) for name in _WAIST_PARALLEL_JOINT_NAMES],
            device=device,
            dtype=torch.long,
        )
        _waist_hf_noise_state[env_key] = {
            "joint_ids": joint_ids,
            "x_prev": torch.zeros(num_envs, n_waist, device=device),
            "y_prev": torch.zeros(num_envs, n_waist, device=device),
        }

    st = _waist_hf_noise_state[env_key]
    if st["x_prev"].shape[0] != num_envs:
        st["x_prev"] = torch.zeros(num_envs, n_waist, device=device)
        st["y_prev"] = torch.zeros(num_envs, n_waist, device=device)

    reset_env_ids = (env.episode_length_buf == 0).nonzero(as_tuple=False).squeeze(-1)
    if reset_env_ids.numel() > 0:
        st["x_prev"][reset_env_ids] = 0.0
        st["y_prev"][reset_env_ids] = 0.0

    policy_dt = float(getattr(env, "step_dt", env.cfg.sim.dt * env.cfg.decimation))
    rc = 1.0 / (2.0 * math.pi * cutoff_hz)
    alpha = rc / (rc + policy_dt)

    white = torch.empty(num_envs, n_waist, device=device).uniform_(-amplitude, amplitude)
    y = alpha * (st["y_prev"] + white - st["x_prev"])
    st["x_prev"] = white
    st["y_prev"] = y

    out = joint_vel.clone()
    out[:, st["joint_ids"]] += y
    return out


def _get_or_create_buffer(env: ManagerBasedEnv, history_length: int = 10) -> CircularBuffer:
    """获取或创建环境对应的历史buffer。
    
    Args:
        env: 环境管理器
        feature_dim: 拼接后的特征维度
        history_length: 历史长度
        
    Returns:
        CircularBuffer对象
    """
    # 使用环境的id作为key
    env_id = id(env)
    
    if env_id not in _proprioception_buffers:
        # CircularBuffer 的构造函数参数可能不同，根据实际API调整
        # 常见形式: CircularBuffer(buffer_size, num_envs, feature_dim, device)
        _proprioception_buffers[env_id] = CircularBuffer(
            max_len=history_length,
            batch_size=env.num_envs,
            device=env.device,
        )
    
    return _proprioception_buffers[env_id]


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    # print(f"robot_body_pos_b: {command.cfg.body_names}")
    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    # print(f"robot_body_ori_b: {command.cfg.body_names}")
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)

def motion_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.body_pos_w,
        command.body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)

def motion_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.body_pos_w,
        command.body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)

def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    # print(f"motion_anchor_pos_b: {command.cfg.body_names}")
    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    # print(f"motion_anchor_ori_b: {command.cfg.body_names}")
    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)

def robot_joint_default_pos(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_joint_default_pos

def command_future_joint_pos(env: ManagerBasedEnv, command_name: str, num_future: int = 4) -> torch.Tensor:
    """返回当前帧 + 未来 num_future 帧的 command (joint_pos)，展平输出。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    # 批量获取，共享索引计算
    data = command.get_future_frames_batch(["joint_pos"], num_future)
    combined = torch.cat([data["joint_pos"]], dim=-1)
    return combined.view(env.num_envs, -1)

def motion_anchor_quat_b_future(env: ManagerBasedEnv, command_name: str, num_future: int = 4) -> torch.Tensor:
    """返回当前帧 + 未来 num_future 帧的 motion anchor 位置和姿态。
    
    位置和姿态都转换到当前帧的坐标系下：
    - 位置：以当前帧的 x y 为原点，z 高度保留（绝对高度）
    - 姿态：将当前帧的 yaw 作为 roll 和 pitch 与世界对齐（即只保留 yaw，roll 和 pitch 设为 0）
    
    Args:
        env: 环境管理器
        command_name: 命令名称
        num_future: 未来帧数量
        
    Returns:
        展平的位置和姿态张量，形状为 (num_envs, num_frames * (3 + 6))
        其中每帧包含：位置 (3,) + 旋转矩阵前两行 (6,)
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 批量获取，共享索引计算
    data = command.get_future_frames_batch(["body_quat_w"], num_future)
    anchor_quat_future = data["body_quat_w"][:, :, command.motion_anchor_body_index]  # (num_envs, num_frames, 4)
    
    num_frames = anchor_quat_future.shape[1]  # num_future + 1 (包含当前帧)
    
    # 获取当前帧（t=0）的位置和姿态作为参考
    anchor_quat_current = command.anchor_quat_w  # (num_envs, 4)
    
    # 扩展维度以匹配未来帧的形状
    anchor_quat_current = anchor_quat_current[:, None, :]  # (num_envs, 1, 4)
    
    # 从当前帧的四元数提取 yaw 角
    # 创建仅包含 yaw 的四元数（用于对齐）
    current_yaw_quat = yaw_quat(anchor_quat_current.squeeze(1))  # (num_envs, 4)
    current_yaw_quat_inv = quat_inv(current_yaw_quat)  # (num_envs, 4)
    
    # 扩展维度以匹配未来帧
    current_yaw_quat_inv_expanded = current_yaw_quat_inv[:, None, :].expand(-1, num_frames, -1)  # (num_envs, num_frames, 4)
    current_yaw_quat_inv_flat = current_yaw_quat_inv_expanded.reshape(-1, 4)  # (num_envs * num_frames, 4)
    
    # 2. 姿态变换：将当前帧的 yaw 作为 roll 和 pitch 与世界对齐
    # 对每个未来帧的姿态应用当前帧 yaw 的逆旋转
    anchor_quat_future_flat = anchor_quat_future.reshape(-1, 4)  # (num_envs * num_frames, 4)
    quat_transformed = quat_mul(current_yaw_quat_inv_flat, anchor_quat_future_flat)  # (num_envs * num_frames, 4)
    quat_transformed = quat_transformed.view(env.num_envs, num_frames, 4)  # (num_envs, num_frames, 4)
    
    # 将四元数转换为旋转矩阵，取前两行
    mat = matrix_from_quat(quat_transformed)  # (num_envs, num_frames, 3, 3)
    ori_flat = mat[..., :2, :].reshape(env.num_envs, num_frames, -1)  # (num_envs, num_frames, 6)
    
    # 展平输出
    return ori_flat.reshape(env.num_envs, -1)  # (num_envs, num_frames * 9)

def motion_anchor_pose_b_future(env: ManagerBasedEnv, command_name: str, num_future: int = 4) -> torch.Tensor:
    """返回当前帧 + 未来 num_future 帧的 motion anchor 位置和姿态。
    
    位置和姿态都转换到当前帧的坐标系下：
    - 位置：以当前帧的 x y 为原点，z 高度保留（绝对高度）
    - 姿态：将当前帧的 yaw 作为 roll 和 pitch 与世界对齐（即只保留 yaw，roll 和 pitch 设为 0）
    
    Args:
        env: 环境管理器
        command_name: 命令名称
        num_future: 未来帧数量
        
    Returns:
        展平的位置和姿态张量，形状为 (num_envs, num_frames * (3 + 6))
        其中每帧包含：位置 (3,) + 旋转矩阵前两行 (6,)
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 批量获取，共享索引计算
    data = command.get_future_frames_batch(["body_pos_w", "body_quat_w"], num_future)
    anchor_pos_future = data["body_pos_w"][:, :, command.motion_anchor_body_index]  # (num_envs, num_frames, 3)
    anchor_quat_future = data["body_quat_w"][:, :, command.motion_anchor_body_index]  # (num_envs, num_frames, 4)
    
    num_frames = anchor_pos_future.shape[1]  # num_future + 1 (包含当前帧)
    
    # 获取当前帧（t=0）的位置和姿态作为参考
    anchor_pos_current = command.anchor_pos_w  # (num_envs, 3)
    anchor_quat_current = command.anchor_quat_w  # (num_envs, 4)
    
    # 扩展维度以匹配未来帧的形状
    anchor_pos_current = anchor_pos_current[:, None, :]  # (num_envs, 1, 3)
    anchor_quat_current = anchor_quat_current[:, None, :]  # (num_envs, 1, 4)
    
    # 从当前帧的四元数提取 yaw 角
    # 创建仅包含 yaw 的四元数（用于对齐）
    current_yaw_quat = yaw_quat(anchor_quat_current.squeeze(1))  # (num_envs, 4)
    current_yaw_quat_inv = quat_inv(current_yaw_quat)  # (num_envs, 4)
    
    # 扩展维度以匹配未来帧
    current_yaw_quat_inv_expanded = current_yaw_quat_inv[:, None, :].expand(-1, num_frames, -1)  # (num_envs, num_frames, 4)
    
    # 1. 位置变换：以当前帧的 x y 为原点，z 高度保留
    # 计算相对于当前帧的位置
    pos_relative = anchor_pos_future - anchor_pos_current  # (num_envs, num_frames, 3)
    
    # 将位置转换到当前帧的 yaw 坐标系（应用 yaw 旋转的逆）
    pos_relative_flat = pos_relative.reshape(-1, 3)  # (num_envs * num_frames, 3)
    current_yaw_quat_inv_flat = current_yaw_quat_inv_expanded.reshape(-1, 4)  # (num_envs * num_frames, 4)
    pos_transformed = quat_apply(current_yaw_quat_inv_flat, pos_relative_flat)  # (num_envs * num_frames, 3)
    pos_transformed = pos_transformed.view(env.num_envs, num_frames, 3)  # (num_envs, num_frames, 3)
    
    # x y 设为 0（以当前帧为原点），z 保留绝对高度
    # pos_transformed[..., 2] = anchor_pos_future[..., 2]  # z 保留绝对高度
    
    # 2. 姿态变换：将当前帧的 yaw 作为 roll 和 pitch 与世界对齐
    # 对每个未来帧的姿态应用当前帧 yaw 的逆旋转
    anchor_quat_future_flat = anchor_quat_future.reshape(-1, 4)  # (num_envs * num_frames, 4)
    quat_transformed = quat_mul(current_yaw_quat_inv_flat, anchor_quat_future_flat)  # (num_envs * num_frames, 4)
    quat_transformed = quat_transformed.view(env.num_envs, num_frames, 4)  # (num_envs, num_frames, 4)
    
    # 将四元数转换为旋转矩阵，取前两行
    mat = matrix_from_quat(quat_transformed)  # (num_envs, num_frames, 3, 3)
    ori_flat = mat[..., :2, :].reshape(env.num_envs, num_frames, -1)  # (num_envs, num_frames, 6)
    
    # 合并位置和姿态
    pose_combined = torch.cat([pos_transformed, ori_flat], dim=-1)  # (num_envs, num_frames, 9)
    
    # 展平输出
    return pose_combined.reshape(env.num_envs, -1)  # (num_envs, num_frames * 9)

def proprioception_observations(
    env: ManagerBasedEnv,
    command_name: str,
    history_length: int = 10,
    apply_noise: bool = True,
    waist_hf_noise_cutoff_hz: float = 6.0,
    waist_hf_noise_amplitude: float = 0.8,
) -> torch.Tensor:
    """获取本体感受观测信息。
    
    Args:
        env: 环境管理器
        
    Returns:
        本体感受观测信息，形状为 (num_envs, feature_dim)
    """
    # 获取当前帧的本体感受信息，并添加噪声
    # command: MotionCommand = env.command_manager.get_term(command_name)

    # motion_anchor_ori_b_noise = motion_anchor_ori_b(env, command_name)
    # motion_anchor_ori_b_noise = motion_anchor_ori_b_noise + torch.empty_like(motion_anchor_ori_b_noise).uniform_(-0.05, 0.05)

    base_projected_gravity = projected_gravity(env)
    if apply_noise:
        base_projected_gravity = base_projected_gravity + torch.empty_like(base_projected_gravity).uniform_(-0.05, 0.05)

    base_ang = mdp.base_ang_vel(env)
    if apply_noise:
        base_ang = base_ang + torch.empty_like(base_ang).uniform_(-0.2, 0.2)
    
    joint_pos = mdp.joint_pos(env)
    if apply_noise:
        joint_pos = joint_pos + torch.empty_like(joint_pos).uniform_(-0.01, 0.01)
    
    joint_vel = mdp.joint_vel(env)
    if apply_noise:
        joint_vel = joint_vel + torch.empty_like(joint_vel).uniform_(-1.0, 1.0)
    
    last_act = mdp.last_action(env)
    
    # 拼接所有本体感受特征
    # proprioception_features = torch.cat([motion_anchor_ori_b_noise, base_projected_gravity, base_ang, joint_pos, joint_vel, last_act], dim=-1)
    proprioception_features = torch.cat([joint_pos, joint_vel * 0.05, base_projected_gravity, base_ang, last_act], dim=-1)
    
    # 获取或创建历史buffer
    proprioception_buffer = _get_or_create_buffer(env, history_length=history_length)
    
    # 检测刚重置的环境（episode_length_buf == 0 表示刚重置）
    reset_env_ids = (env.episode_length_buf == 0).nonzero(as_tuple=False).squeeze(-1)
    if reset_env_ids.numel() > 0:
        proprioception_buffer.reset(reset_env_ids)
    
    # 更新buffer：添加当前帧的特征
    proprioception_buffer.append(proprioception_features)
        
    proprioception_history = proprioception_buffer.buffer.reshape(env.num_envs, -1)  # 展平: (num_envs, history_length * feature_dim)
    return proprioception_history


def _joint_indices_from_asset_cfg(command: MotionCommand, asset_cfg: SceneEntityCfg) -> torch.Tensor | slice:
    """使用 Isaac Lab 已解析的 ``SceneEntityCfg.joint_ids`` 获取 motion joint index。"""
    if asset_cfg.joint_ids == slice(None):
        return slice(None)
    return torch.tensor(asset_cfg.joint_ids, dtype=torch.long, device=command.device)


def motion_command_observations(
    env: ManagerBasedEnv, 
    command_name: str = "motion", 
    num_past: int = 10, 
    num_future: int = 10,
    step: int = 1,
    override_asset_cfg: SceneEntityCfg | None = None,
    override_step: int | None = None,
    apply_noise: bool = True,
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    data = command.get_window_frames_batch(
        ["body_quat_w", "body_pos_w", "joint_pos", "joint_vel"],
        num_past,
        num_future,
        step=step,
    )
    
    anchor_quat_w = data["body_quat_w"][:, :, command.motion_anchor_body_index]  # (num_envs, num_frames, 4)
    anchor_pos_w = data["body_pos_w"][:, :, command.motion_anchor_body_index]  # (num_envs, num_frames, 3)
    num_frames = num_past + num_future + 1
    # print(f"robot_body_ori_b: {command.cfg.body_names}")
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_frames, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_frames, 1),
        anchor_pos_w,
        anchor_quat_w,
    )

    mat = matrix_from_quat(ori_b)
    anchor_ori_b = mat[..., :2].reshape(env.num_envs, num_frames, 6)

    joint_pos = data["joint_pos"]
    joint_vel = data["joint_vel"]
    if override_asset_cfg is not None and override_step is not None and override_step != step:
        override_joint_ids = _joint_indices_from_asset_cfg(command, override_asset_cfg)
        override_data = command.get_window_frames_batch(
            ["joint_pos", "joint_vel"],
            num_past,
            num_future,
            step=override_step,
        )
        joint_pos = joint_pos.clone()
        joint_vel = joint_vel.clone()
        joint_pos[:, :, override_joint_ids] = override_data["joint_pos"][:, :, override_joint_ids]
        joint_vel[:, :, override_joint_ids] = override_data["joint_vel"][:, :, override_joint_ids]

    if apply_noise:
        joint_pos = joint_pos + torch.empty_like(joint_pos).uniform_(-0.01, 0.01)
        joint_vel = joint_vel + torch.empty_like(joint_vel).uniform_(-0.2, 0.2)
        anchor_ori_b = anchor_ori_b + torch.empty_like(anchor_ori_b).uniform_(-0.03, 0.03)
    command = torch.cat([joint_pos, joint_vel, anchor_ori_b], dim=-1)

    return command.reshape(env.num_envs, -1)

def motion_command_observations_critic(
    env: ManagerBasedEnv, 
    command_name: str = "motion", 
    num_past: int = 10, 
    num_future: int = 10,
    step: int = 1,
    override_asset_cfg: SceneEntityCfg | None = None,
    override_step: int | None = None,
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    data = command.get_window_frames_batch(
        ["body_quat_w", "body_pos_w", "joint_pos", "joint_vel"],
        num_past,
        num_future,
        step=step,
    )
    
    anchor_quat_w = data["body_quat_w"][:, :, command.motion_anchor_body_index]  # (num_envs, num_frames, 4)
    anchor_pos_w = data["body_pos_w"][:, :, command.motion_anchor_body_index]  # (num_envs, num_frames, 3)
    num_frames = num_past + num_future + 1
    # print(f"robot_body_ori_b: {command.cfg.body_names}")
    anchor_pos_b, anchor_ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_frames, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_frames, 1),
        anchor_pos_w,
        anchor_quat_w,
    )

    mat = matrix_from_quat(anchor_ori_b)
    anchor_ori_b = mat[..., :2].reshape(env.num_envs, num_frames, 6)

    joint_pos = data["joint_pos"]
    joint_vel = data["joint_vel"]
    if override_asset_cfg is not None and override_step is not None and override_step != step:
        override_joint_ids = _joint_indices_from_asset_cfg(command, override_asset_cfg)
        override_data = command.get_window_frames_batch(
            ["joint_pos", "joint_vel"],
            num_past,
            num_future,
            step=override_step,
        )
        joint_pos = joint_pos.clone()
        joint_vel = joint_vel.clone()
        joint_pos[:, :, override_joint_ids] = override_data["joint_pos"][:, :, override_joint_ids]
        joint_vel[:, :, override_joint_ids] = override_data["joint_vel"][:, :, override_joint_ids]
    command = torch.cat([joint_pos, joint_vel, anchor_pos_b, anchor_ori_b], dim=-1)

    return command.reshape(env.num_envs, -1)

def mimic_observations(env: ManagerBasedEnv, command_name: str = "motion", apply_noise: bool = False) -> torch.Tensor:

    command: MotionCommand = env.command_manager.get_term(command_name)

    base_projected_gravity = projected_gravity(env)
    if apply_noise:
        base_projected_gravity = base_projected_gravity + torch.empty_like(base_projected_gravity).uniform_(-0.05, 0.05)

    base_ang = mdp.base_ang_vel(env)
    if apply_noise:
        base_ang = base_ang + torch.empty_like(base_ang).uniform_(-0.2, 0.2)
    
    joint_pos = mdp.joint_pos(env)
    if apply_noise:
        joint_pos = joint_pos + torch.empty_like(joint_pos).uniform_(-0.01, 0.01)
    
    joint_vel = mdp.joint_vel(env)
    if apply_noise:
        joint_vel = joint_vel + torch.empty_like(joint_vel).uniform_(-0.5, 0.5)
        # joint_vel = _add_waist_parallel_joint_vel_hf_noise(
        #     env,
        #     joint_vel,
        #     cutoff_hz=6.0,
        #     amplitude=0.8,
        # )
    
    last_act = mdp.last_action(env)

    command_joint_pos = command.joint_pos
    command_joint_vel = command.joint_vel
    command_anchor_ori_b = motion_anchor_ori_b(env, command_name)

    if apply_noise:
        command_anchor_ori_b = command_anchor_ori_b + torch.empty_like(command_anchor_ori_b).uniform_(-0.05, 0.05)
    
    return torch.cat([joint_pos, joint_vel, base_projected_gravity, base_ang, last_act, 
                      command_joint_pos, command_joint_vel, command_anchor_ori_b], dim=-1).reshape(env.num_envs, -1)