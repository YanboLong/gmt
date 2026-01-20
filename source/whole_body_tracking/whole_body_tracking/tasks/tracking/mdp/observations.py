from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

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


def command_future(env: ManagerBasedEnv, command_name: str, num_future: int = 4) -> torch.Tensor:
    """返回当前帧 + 未来 num_future 帧的 command (joint_pos + joint_vel)，展平输出。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    # 批量获取，共享索引计算
    data = command.get_future_frames_batch(["joint_pos", "joint_vel"], num_future)
    combined = torch.cat([data["joint_pos"], data["joint_vel"]], dim=-1)
    return combined.view(env.num_envs, -1)


def motion_anchor_ori_b_future(env: ManagerBasedEnv, command_name: str, num_future: int = 4) -> torch.Tensor:
    """返回当前帧 + 未来 num_future 帧的 motion anchor orientation (相对于 robot anchor)，展平输出。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    # 批量获取，共享索引计算
    data = command.get_future_frames_batch(["body_pos_w", "body_quat_w"], num_future)
    anchor_pos_future = data["body_pos_w"][:, :, command.motion_anchor_body_index]
    anchor_quat_future = data["body_quat_w"][:, :, command.motion_anchor_body_index]
    
    num_frames = num_future + 1
    robot_anchor_pos = command.robot_anchor_pos_w[:, None, :].expand(-1, num_frames, -1)
    robot_anchor_quat = command.robot_anchor_quat_w[:, None, :].expand(-1, num_frames, -1)
    
    _, ori = subtract_frame_transforms(
        robot_anchor_pos.reshape(-1, 3),
        robot_anchor_quat.reshape(-1, 4),
        anchor_pos_future.reshape(-1, 3),
        anchor_quat_future.reshape(-1, 4),
    )
    ori = ori.view(env.num_envs, num_frames, 4)
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(env.num_envs, -1)