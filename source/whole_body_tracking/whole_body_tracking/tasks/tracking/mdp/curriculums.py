"""Curriculum terms that adapt reward ``std`` (Gaussian bandwidth) online.

奖励形如 ``exp(-err² / std²)``。对误差的梯度在 ``err ≈ std / sqrt(2)`` 附近最大：
误差远大于 std 时奖励和梯度都接近 0，远小于 std 时奖励接近满分、梯度也消失。

`adaptive_std_from_tracking_error` 用近期 RMS 误差的 EMA 把 std 调到 ``k * EMA``，
使典型误差落在梯度较陡的一段。默认只收紧不放宽。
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
                "body_lin_vel", "body_ang_vel", "vr_5point")


def _rms(sq: torch.Tensor) -> torch.Tensor:
    """``exp(-sq / std²)`` 里的 sq 对应的均方根，和 std 同一量纲。"""
    return torch.sqrt(sq.clamp(min=0.0))


def _compute_tracking_error(
    command: MotionCommand,
    error_type: str,
    body_names: list[str] | None,
    body_offsets: list[list[float]] | None = None,
) -> torch.Tensor:
    """每个环境的 RMS 误差，与对应 ``exp(-err² / std²)`` 奖励里的 err 一致。shape=(num_envs,)。"""
    if error_type == "anchor_pos":
        return torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=-1)

    if error_type == "anchor_ori":
        return quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w)

    if error_type == "vr_5point":
        if not body_names or body_offsets is None:
            raise ValueError("error_type='vr_5point' requires body_names and body_offsets.")
        from isaaclab.utils.math import quat_apply, quat_inv

        from whole_body_tracking.tasks.tracking.mdp.rewards import (
            _body_pos_w_with_offsets,
            _motion_body_row_indices,
        )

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
        sq = torch.sum(torch.square(robot_local - ref_local), dim=-1).mean(-1)
        return _rms(sq)

    if error_type in ("body_pos", "body_ori", "body_pos_global", "body_ori_global",
                      "body_lin_vel", "body_ang_vel"):
        idx = [i for i, n in enumerate(command.cfg.body_names)
               if body_names is None or n in body_names]
        if error_type == "body_pos":
            d = command.body_pos_relative_w[:, idx] - command.robot_body_pos_w[:, idx]
            return _rms(torch.sum(torch.square(d), dim=-1).mean(-1))
        if error_type == "body_pos_global":
            d = command.body_pos_w[:, idx] - command.robot_body_pos_w[:, idx]
            return _rms(torch.sum(torch.square(d), dim=-1).mean(-1))
        if error_type == "body_ori":
            ang = quat_error_magnitude(
                command.body_quat_relative_w[:, idx], command.robot_body_quat_w[:, idx]
            )
            return _rms(torch.square(ang).mean(-1))
        if error_type == "body_ori_global":
            ang = quat_error_magnitude(
                command.body_quat_w[:, idx], command.robot_body_quat_w[:, idx]
            )
            return _rms(torch.square(ang).mean(-1))
        if error_type == "body_lin_vel":
            d = command.body_lin_vel_w[:, idx] - command.robot_body_lin_vel_w[:, idx]
            return _rms(torch.sum(torch.square(d), dim=-1).mean(-1))
        if error_type == "body_ang_vel":
            d = command.body_ang_vel_w[:, idx] - command.robot_body_ang_vel_w[:, idx]
            return _rms(torch.sum(torch.square(d), dim=-1).mean(-1))

    raise ValueError(f"Unknown error_type={error_type}. Expected one of {_ERROR_TYPES}.")


# 跨调用持久化的 EMA。ema 留在 GPU 上，只在真正改 std 时取回一次标量。
_STATE: dict[str, dict] = {}
_PUSH_VELOCITY_STATE: dict[tuple[int, str], dict[str, tuple[float, float]]] = {}


def adaptive_std_from_tracking_error(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    term_name: str,
    command_name: str = "motion",
    error_type: str = "anchor_pos",
    body_names: list[str] | None = None,
    body_offsets: list[list[float]] | None = None,
    k: float = 1.5,
    std_min: float = 0.1,
    std_max: float = 1.0,
    ema_alpha: float = 0.01,
    warmup_steps: int = 2_000,
    update_every: int = 1200,
    monotonic: bool = True,
) -> torch.Tensor:
    """把某个 RewTerm 的 ``std`` 调到 ``k`` 倍近期 RMS 误差。

    ``k ≈ 1.5`` 时，当前误差落在 ``exp(-err²/std²)`` 梯度较陡的一侧（最陡在 ``std/sqrt(2)``）。
    std 是全局标量，只能对准误差分布的主体；误差远大于均值的难动作仍会落在梯度为零的尾巴。
    ``monotonic=False`` 时放宽方向存在正反馈（误差大 → std 宽 → 拉力弱 → 误差更大），
    只在 ``std_max`` 不高于手调初值时使用。

    Args:
        term_name: 要调整的 RewTerm 名字（例如 ``"motion_body_pos"``）。
        error_type: 取哪种误差做 EMA，见 ``_ERROR_TYPES``。须和该奖励的误差定义一致。
        body_names / body_offsets: ``vr_5point`` 必须给出，与奖励项相同。
        k: 目标 std = k * EMA(RMS)。
        std_min / std_max: std 的硬性上下界，防止曲面塌掉或在训练初期放得过宽。
        ema_alpha: 每次调用的 EMA 系数。课程在 reset 时被调用，12k 环境上几乎每步都会进来。
        warmup_steps: 此期间只累计 EMA，不改 std。
        update_every: 每隔多少 env step 才把 std 写回奖励项，避免每步同步。
        monotonic: True 时 std 只减不增。

    Returns:
        当前 std 的 CPU 标量，供课程日志使用。
    """
    del env_ids
    cmd: MotionCommand = env.command_manager.get_term(command_name)
    err_mean = _compute_tracking_error(cmd, error_type, body_names, body_offsets).detach().mean()

    state = _STATE.get(term_name)
    if state is None:
        state = {"ema": err_mean, "std": float("nan"), "std_tensor": None}
        _STATE[term_name] = state
    else:
        state["ema"].mul_(1.0 - ema_alpha).add_(err_mean, alpha=ema_alpha)

    step = int(env.common_step_counter)
    if state["std"] != state["std"] or (step >= warmup_steps and step % max(1, update_every) == 0):
        term_cfg = env.reward_manager.get_term_cfg(term_name)
        cur_std = float(term_cfg.params.get("std", std_max))
        if state["std"] != state["std"]:
            state["std"] = cur_std
        if step >= warmup_steps and step % max(1, update_every) == 0:
            target = k * float(state["ema"].item())
            target = min(std_max, max(std_min, target))
            if monotonic:
                target = min(cur_std, target)
            if abs(target - cur_std) > 1e-6:
                term_cfg.params["std"] = float(target)
                env.reward_manager.set_term_cfg(term_name, term_cfg)
            state["std"] = float(target)

    if state["std_tensor"] is None or float(state["std_tensor"]) != state["std"]:
        state["std_tensor"] = torch.tensor(state["std"])
    return state["std_tensor"]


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
