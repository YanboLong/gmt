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


# 全局 termination 计数器字典，key为 (env_id, termination_func_name)
# 存储每个环境连续满足条件的步数
_termination_counters: dict[tuple[int, str], torch.Tensor] = {}
# 存储每个 termination 条件需要的步数阈值
_termination_thresholds: dict[tuple[int, str], int] = {}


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


def _get_or_create_termination_counter(env: ManagerBasedRLEnv, func_name: str, duration_seconds: float = 0.5) -> tuple[torch.Tensor, int]:
    """获取或创建 termination 计数器。
    
    Args:
        env: 环境管理器
        func_name: termination 函数名称（用于区分不同的 termination 条件）
        duration_seconds: 需要连续满足条件的时长（秒）
        
    Returns:
        (counter, threshold): 计数器张量和阈值步数
    """
    env_id = id(env)
    key = (env_id, func_name)
    
    if key not in _termination_counters:
        # 计算需要的步数：假设控制时间步长为 decimation * sim.dt
        # 默认 decimation=4, sim.dt=0.005，所以控制步长 = 0.02秒
        # 为了更通用，我们使用 env.cfg 来获取实际值
        try:
            control_dt = env.cfg.decimation * env.cfg.sim.dt
        except AttributeError:
            # 如果无法获取，使用默认值
            control_dt = 0.02
        num_steps = int(duration_seconds / control_dt)
        
        # 初始化计数器为0
        _termination_counters[key] = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        _termination_thresholds[key] = num_steps
    
    return _termination_counters[key], _termination_thresholds[key]


def _check_continuous_termination(
    env: ManagerBasedRLEnv, 
    condition: torch.Tensor, 
    func_name: str, 
    duration_seconds: float = 0.5
) -> torch.Tensor:
    """检查是否连续满足 termination 条件（优化版本：使用计数器而非缓冲区）。
    
    Args:
        env: 环境管理器
        condition: 当前步是否满足条件，形状 (num_envs,)，dtype=bool
        func_name: termination 函数名称
        duration_seconds: 需要连续满足条件的时长（秒）
        
    Returns:
        是否应该终止，形状 (num_envs,)，dtype=bool
    """
    counter, threshold = _get_or_create_termination_counter(env, func_name, duration_seconds)
    
    # 检测刚重置的环境，重置计数器
    reset_env_ids = (env.episode_length_buf == 0).nonzero(as_tuple=False).squeeze(-1)
    if reset_env_ids.numel() > 0:
        counter[reset_env_ids] = 0
    
    # 更新计数器：满足条件则+1，否则重置为0
    # 使用原地操作以提高效率
    condition_int = condition.long()  # (num_envs,)
    # 先乘以条件：满足条件的保持原值，不满足的变为0
    counter.mul_(condition_int)
    # 再加上条件：满足条件的+1，不满足的保持0
    counter.add_(condition_int)
    
    # 检查是否达到阈值
    all_satisfied = counter >= threshold
    
    return all_satisfied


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
