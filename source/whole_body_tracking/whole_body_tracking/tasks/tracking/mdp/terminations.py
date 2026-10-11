from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.managers import SceneEntityCfg

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand
from whole_body_tracking.tasks.tracking.mdp.rewards import _get_body_indexes
from whole_body_tracking.utils.termination_counters import (
    check_continuous_termination as _check_continuous_termination,
)


def _compute_curriculum_threshold(
    env: ManagerBasedRLEnv,
    initial_threshold: float,
    final_threshold: float,
    warmup_steps: int,
    curriculum_steps: int,
    schedule: str = "linear",
    current_step: int | None = None
) -> float:
    """计算课程学习中的动态阈值。
    
    Args:
        env: 环境管理器
        initial_threshold: 初始阈值（宽松，训练初期使用）
        final_threshold: 最终阈值（严格，训练后期使用）
        warmup_steps: 冷启动步数（此期间使用 initial_threshold）
        curriculum_steps: 课程学习步数（从 initial 到 final 的过渡时间）
        schedule: 调度类型，"linear" 或 "cosine"
        current_step: 当前训练步数（可选，如果不提供则尝试从 env 获取）
        
    Returns:
        当前应该使用的阈值
    """
    # 获取当前训练步数
    if current_step is None:
        return initial_threshold
    
    # 冷启动期间：使用初始阈值（宽松）
    if current_step < warmup_steps:
        return initial_threshold
    
    # 课程学习期间：从初始阈值过渡到最终阈值
    if curriculum_steps > 0 and current_step < warmup_steps + curriculum_steps:
        progress = float(current_step - warmup_steps) / float(curriculum_steps)
        progress = max(0.0, min(1.0, progress))
        
        if schedule == "cosine":
            # 余弦调度：平滑过渡
            alpha = 0.5 - 0.5 * math.cos(math.pi * progress)
        else:
            # 线性调度：线性过渡
            alpha = progress
        
        threshold = initial_threshold * (1 - alpha) + final_threshold * alpha
        return threshold
    
    # 课程学习结束后：使用最终阈值（严格）
    return final_threshold


def bad_anchor_pos(
    env: ManagerBasedRLEnv, 
    command_name: str, 
    threshold: float,
    curriculum_initial_threshold: float | None = None,
    curriculum_final_threshold: float | None = None,
    curriculum_warmup_s: float = 0,
    curriculum_s: float = 0,
    curriculum_schedule: str = "linear"
) -> torch.Tensor:
    """检查 anchor 位置是否超出阈值。
    
    Args:
        env: 环境管理器
        command_name: 命令管理器中的命令名称
        threshold: 基础阈值（如果启用课程学习，这是最终阈值）
        curriculum_initial_threshold: 课程学习初始阈值（宽松），None 表示不使用课程学习
        curriculum_final_threshold: 课程学习最终阈值（严格），None 则使用 threshold
        curriculum_warmup_steps: 冷启动步数（此期间使用初始阈值）
        curriculum_steps: 课程学习步数（从初始到最终的过渡时间）
        curriculum_schedule: 调度类型，"linear" 或 "cosine"
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 课程学习：动态调整阈值
    if curriculum_initial_threshold is not None:
        warmup_steps = max(0, int(round(curriculum_warmup_s / max(command.sim_dt, 1e-12))))
        ramp_steps = max(0, int(round(curriculum_s / max(command.sim_dt, 1e-12))))
        final_threshold = curriculum_final_threshold if curriculum_final_threshold is not None else threshold
        current_threshold = _compute_curriculum_threshold(
            env, curriculum_initial_threshold, final_threshold,
            warmup_steps, ramp_steps, curriculum_schedule, current_step=command._global_sim_step
        )
    else:
        current_threshold = threshold
    
    condition = torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > current_threshold
    return _check_continuous_termination(env, condition, "bad_anchor_pos")


def bad_anchor_pos_z_only(
    env: ManagerBasedRLEnv, 
    command_name: str, 
    threshold: float,
    curriculum_initial_threshold: float | None = None,
    curriculum_final_threshold: float | None = None,
    curriculum_warmup_s: float = 0,
    curriculum_s: float = 0,
    curriculum_schedule: str = "linear"
) -> torch.Tensor:
    """检查 anchor Z 位置是否超出阈值。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    
    # 课程学习：动态调整阈值
    if curriculum_initial_threshold is not None:
        warmup_steps = max(0, int(round(curriculum_warmup_s / max(command.sim_dt, 1e-12))))
        ramp_steps = max(0, int(round(curriculum_s / max(command.sim_dt, 1e-12))))
        final_threshold = curriculum_final_threshold if curriculum_final_threshold is not None else threshold
        current_threshold = _compute_curriculum_threshold(
            env, curriculum_initial_threshold, final_threshold,
            warmup_steps, ramp_steps, curriculum_schedule, current_step=command._global_sim_step
        )
    else:
        current_threshold = threshold
    
    condition = torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > current_threshold
    return _check_continuous_termination(env, condition, "bad_anchor_pos_z_only")


def bad_anchor_ori(
    env: ManagerBasedRLEnv, 
    asset_cfg: SceneEntityCfg, 
    command_name: str, 
    threshold: float,
    curriculum_initial_threshold: float | None = None,
    curriculum_final_threshold: float | None = None,
    curriculum_warmup_s: float = 0,
    curriculum_s: float = 0,
    curriculum_schedule: str = "linear"
) -> torch.Tensor:
    """检查 anchor 姿态是否超出阈值。"""
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    command: MotionCommand = env.command_manager.get_term(command_name)
    gravity_w = asset.data.GRAVITY_VEC_W.torch
    motion_projected_gravity_b = math_utils.quat_apply_inverse(command.anchor_quat_w, gravity_w)

    robot_projected_gravity_b = math_utils.quat_apply_inverse(command.robot_anchor_quat_w, gravity_w)

    # 课程学习：动态调整阈值
    if curriculum_initial_threshold is not None:
        warmup_steps = max(0, int(round(curriculum_warmup_s / max(command.sim_dt, 1e-12))))
        ramp_steps = max(0, int(round(curriculum_s / max(command.sim_dt, 1e-12))))
        final_threshold = curriculum_final_threshold if curriculum_final_threshold is not None else threshold
        current_threshold = _compute_curriculum_threshold(
            env, curriculum_initial_threshold, final_threshold,
            warmup_steps, ramp_steps, curriculum_schedule, current_step=command._global_sim_step
        )
    else:
        current_threshold = threshold

    condition = (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > current_threshold
    return _check_continuous_termination(env, condition, "bad_anchor_ori")


def bad_motion_body_pos(
    env: ManagerBasedRLEnv, 
    command_name: str, 
    threshold: float, 
    body_names: list[str] | None = None,
    curriculum_initial_threshold: float | None = None,
    curriculum_final_threshold: float | None = None,
    curriculum_warmup_s: float = 0,
    curriculum_s: float = 0,
    curriculum_schedule: str = "linear"
) -> torch.Tensor:
    """检查 body 位置是否超出阈值。"""
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.norm(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes], dim=-1)
    
    # 课程学习：动态调整阈值
    if curriculum_initial_threshold is not None:
        warmup_steps = max(0, int(round(curriculum_warmup_s / max(command.sim_dt, 1e-12))))
        ramp_steps = max(0, int(round(curriculum_s / max(command.sim_dt, 1e-12))))
        final_threshold = curriculum_final_threshold if curriculum_final_threshold is not None else threshold
        current_threshold = _compute_curriculum_threshold(
            env, curriculum_initial_threshold, final_threshold,
            warmup_steps, ramp_steps, curriculum_schedule, current_step=command._global_sim_step
        )
    else:
        current_threshold = threshold
    
    condition = torch.any(error > current_threshold, dim=-1)
    return _check_continuous_termination(env, condition, "bad_motion_body_pos")


def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv, 
    command_name: str, 
    threshold: float, 
    body_names: list[str] | None = None,
    curriculum_initial_threshold: float | None = None,
    curriculum_final_threshold: float | None = None,
    curriculum_warmup_s: float = 0,
    curriculum_s: float = 0,
    curriculum_schedule: str = "linear"
) -> torch.Tensor:
    """检查 body Z 位置是否超出阈值。"""
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.abs(command.body_pos_relative_w[:, body_indexes, -1] - command.robot_body_pos_w[:, body_indexes, -1])
    
   # 课程学习：动态调整阈值
    if curriculum_initial_threshold is not None:
        warmup_steps = max(0, int(round(curriculum_warmup_s / max(command.sim_dt, 1e-12))))
        ramp_steps = max(0, int(round(curriculum_s / max(command.sim_dt, 1e-12))))
        final_threshold = curriculum_final_threshold if curriculum_final_threshold is not None else threshold
        current_threshold = _compute_curriculum_threshold(
            env, curriculum_initial_threshold, final_threshold,
            warmup_steps, ramp_steps, curriculum_schedule, current_step=command._global_sim_step
        )
    else:
        current_threshold = threshold
    
    condition = torch.any(error > current_threshold, dim=-1)
    return _check_continuous_termination(env, condition, "bad_motion_body_pos_z_only")
