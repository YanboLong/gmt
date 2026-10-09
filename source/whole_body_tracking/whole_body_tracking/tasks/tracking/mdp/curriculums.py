"""Curriculum terms that adapt reward ``std`` (Gaussian bandwidth) online.

核心思路：reward 形如 ``exp(-err / std**2)``，std 是容忍带宽。训练中若不收紧 std，
policy 一旦进入 "err ~ std" 的区域就几乎拿满分，失去继续降低误差的梯度。

`adaptive_std_from_tracking_error` 通过在线维护近期误差的 EMA（指数移动平均），把
std 逐步收紧到 ``k * EMA(err)``，并在 ``[std_min, std_max]`` 内 clamp。由于 std 只
和 EMA 同量纲，这里统一把二范数误差（未平方）作为 EMA 的观测量。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_error_magnitude

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_ERROR_TYPES = ("anchor_pos", "anchor_ori", "body_pos", "body_ori",
                "body_pos_global", "body_ori_global",
                "body_lin_vel", "body_ang_vel")


def _compute_tracking_error(
    command: MotionCommand, error_type: str, body_names: list[str] | None
) -> torch.Tensor:
    """返回每个环境的标量误差（已取 sqrt / 角度量纲），用来驱动 EMA。shape=(num_envs,)。"""
    if error_type == "anchor_pos":
        return torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=-1)

    if error_type == "anchor_ori":
        return quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w)

    if error_type in ("body_pos", "body_ori", "body_pos_global", "body_ori_global",
                      "body_lin_vel", "body_ang_vel"):
        idx = [i for i, n in enumerate(command.cfg.body_names)
               if body_names is None or n in body_names]
        if error_type == "body_pos":
            d = command.body_pos_relative_w[:, idx] - command.robot_body_pos_w[:, idx]
            return torch.norm(d, dim=-1).mean(-1)
        if error_type == "body_pos_global":
            d = command.body_pos_w[:, idx] - command.robot_body_pos_w[:, idx]
            return torch.norm(d, dim=-1).mean(-1)
        if error_type == "body_ori":
            return quat_error_magnitude(
                command.body_quat_relative_w[:, idx], command.robot_body_quat_w[:, idx]
            ).mean(-1)
        if error_type == "body_ori_global":
            return quat_error_magnitude(
                command.body_quat_w[:, idx], command.robot_body_quat_w[:, idx]
            ).mean(-1)
        if error_type == "body_lin_vel":
            d = command.body_lin_vel_w[:, idx] - command.robot_body_lin_vel_w[:, idx]
            return torch.norm(d, dim=-1).mean(-1)
        if error_type == "body_ang_vel":
            d = command.body_ang_vel_w[:, idx] - command.robot_body_ang_vel_w[:, idx]
            return torch.norm(d, dim=-1).mean(-1)

    raise ValueError(f"Unknown error_type={error_type}. Expected one of {_ERROR_TYPES}.")


# 跨调用持久化的 EMA 状态：{term_name -> {"ema": float, "std": float}}。
_STATE: dict[str, dict[str, float]] = {}
_PUSH_VELOCITY_STATE: dict[tuple[int, str], dict[str, tuple[float, float]]] = {}


def adaptive_std_from_tracking_error(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    term_name: str,
    command_name: str = "motion",
    error_type: str = "anchor_pos",
    body_names: list[str] | None = None,
    k: float = 1.5,
    std_min: float = 0.1,
    std_max: float = 1.0,
    ema_alpha: float = 0.01,
    warmup_steps: int = 2_000,
    update_every: int = 50,
    monotonic: bool = True,
) -> torch.Tensor:
    """根据近期跟踪误差的 EMA 动态收紧某个 RewTerm 的 ``std``。

    Args:
        term_name: 要调整的 RewTerm 名字（例如 ``"motion_global_anchor_pos"``）。
        param_name 固定为 ``"std"``。
        command_name: 对应的 MotionCommand 名字，默认 ``"motion"``。
        error_type: 取哪种误差做 EMA，见 ``_ERROR_TYPES``。
        body_names: 仅对 body_* 类误差有效，None 表示所有 body。
        k: 目标 std = k * EMA(err)。建议 1.2 ~ 2.0，过小会让奖励曲面变尖导致梯度不稳。
        std_min / std_max: std 的硬性上下界，**必须设 std_min 防止曲面塌陷**。
        ema_alpha: EMA 更新系数（越小越平滑）。
        warmup_steps: 前 warmup_steps 个 env step 仅累计 EMA 不改 std。
        update_every: 每多少 env step 刷一次 term_cfg.params["std"]。
        monotonic: True 时 std 只减不增，避免后期策略退步时又放宽标准。

    Returns:
        当前设置的 std（标量 tensor），方便在 TensorBoard 里看曲线。
    """
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    err = _compute_tracking_error(cmd, error_type, body_names).detach()
    err_mean = err.mean().item()

    state = _STATE.setdefault(term_name, {"ema": err_mean, "std": float("nan")})
    state["ema"] = (1.0 - ema_alpha) * state["ema"] + ema_alpha * err_mean

    term_cfg = env.reward_manager.get_term_cfg(term_name)
    cur_std = float(term_cfg.params.get("std", std_max))
    if state["std"] != state["std"]:  # NaN
        state["std"] = cur_std

    step = env.common_step_counter
    if step >= warmup_steps and step % max(1, update_every) == 0:
        target = k * state["ema"]
        target = min(std_max, max(std_min, target))
        if monotonic:
            target = min(cur_std, target)
        if abs(target - cur_std) > 1e-6:
            term_cfg.params["std"] = float(target)
            env.reward_manager.set_term_cfg(term_name, term_cfg)
            state["std"] = float(target)

    return torch.tensor(state["std"], device=env.device)


def action_scale_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    action_term_name: str = "joint_pos",
    initial_scale_mult: float = 2.0,
    final_scale_mult: float = 1.0,
    warmup_steps: int = 2_000,
    ramp_steps: int = 20_000,
    schedule: str = "linear",
    update_every: int = 50,
) -> torch.Tensor:
    """Curriculum on action scale: high early, then decay to nominal."""
    del env_ids
    term = env.action_manager.get_term(action_term_name)
    if not hasattr(term, "_scale_nominal_for_curriculum"):
        term._scale_nominal_for_curriculum = term._scale.clone()

    step = int(env.common_step_counter)
    if step <= warmup_steps:
        mult = float(initial_scale_mult)
    elif ramp_steps <= 0:
        mult = float(final_scale_mult)
    else:
        x = min(1.0, max(0.0, float(step - warmup_steps) / float(ramp_steps)))
        if schedule == "cosine":
            x = 0.5 * (1.0 - math.cos(math.pi * x))
        mult = float(initial_scale_mult + (final_scale_mult - initial_scale_mult) * x)

    if step % max(1, update_every) == 0:
        term._scale[:] = term._scale_nominal_for_curriculum * mult
    return torch.tensor(mult, device=env.device)


def push_velocity_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    term_name: str = "push_robot",
    initial_velocity_mult: float = 0.0,
    final_velocity_mult: float = 1.0,
    warmup_steps: int = 2_000,
    ramp_steps: int = 20_000,
    schedule: str = "linear",
    update_every: int = 50,
) -> torch.Tensor:
    """Curriculum on push velocity range: from weak to configured strength."""
    del env_ids
    step = int(env.common_step_counter)
    try:
        term_cfg = env.event_manager.get_term_cfg(term_name)
    except ValueError:
        # play_mode() 会关掉 push_robot，课程项可以仍在配置里。
        return torch.tensor(0.0, device=env.device)

    cache_key = (id(env), term_name)
    if cache_key not in _PUSH_VELOCITY_STATE:
        _PUSH_VELOCITY_STATE[cache_key] = {
            k: (float(v[0]), float(v[1])) for k, v in term_cfg.params["velocity_range"].items()
        }
    nominal_range = _PUSH_VELOCITY_STATE[cache_key]

    if step <= warmup_steps:
        mult = float(initial_velocity_mult)
    elif ramp_steps <= 0:
        mult = float(final_velocity_mult)
    else:
        x = min(1.0, max(0.0, float(step - warmup_steps) / float(ramp_steps)))
        if schedule == "cosine":
            x = 0.5 * (1.0 - math.cos(math.pi * x))
        mult = float(initial_velocity_mult + (final_velocity_mult - initial_velocity_mult) * x)

    if step % max(1, update_every) == 0:
        # 防御式清理：避免旧版本把缓存字段写入 params 后继续透传到事件函数。
        term_cfg.params.pop("velocity_range_nominal_for_curriculum", None)
        new_velocity_range = {
            k: (float(v[0]) * mult, float(v[1]) * mult) for k, v in nominal_range.items()
        }
        term_cfg.params["velocity_range"] = new_velocity_range
        env.event_manager.set_term_cfg(term_name, term_cfg)
    return torch.tensor(mult, device=env.device)


def reward_weight_curriculum(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    term_name: str,
    initial_weight: float,
    final_weight: float,
    warmup_steps: int = 2_000,
    ramp_steps: int = 20_000,
    schedule: str = "linear",
    update_every: int = 50,
) -> torch.Tensor:
    """Curriculum on reward term weight."""
    del env_ids
    step = int(env.common_step_counter)
    if step <= warmup_steps:
        weight = float(initial_weight)
    elif ramp_steps <= 0:
        weight = float(final_weight)
    else:
        x = min(1.0, max(0.0, float(step - warmup_steps) / float(ramp_steps)))
        if schedule == "cosine":
            x = 0.5 * (1.0 - math.cos(math.pi * x))
        weight = float(initial_weight + (final_weight - initial_weight) * x)

    if step % max(1, update_every) == 0:
        term_cfg = env.reward_manager.get_term_cfg(term_name)
        if abs(float(term_cfg.weight) - weight) > 1e-8:
            term_cfg.weight = weight
            env.reward_manager.set_term_cfg(term_name, term_cfg)
    return torch.tensor(weight, device=env.device)
