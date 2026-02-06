from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets.articulation.articulation import math_utils
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_inv,
    quat_mul,
    subtract_frame_transforms,
    yaw_quat,
)

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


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