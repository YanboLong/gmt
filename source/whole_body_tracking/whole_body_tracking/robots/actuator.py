from __future__ import annotations

import torch
from collections.abc import Sequence

from isaaclab.actuators import ImplicitActuator, ImplicitActuatorCfg, IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions
import isaaclab.utils.math as math_utils

class SmoothIdealPDActuator(IdealPDActuator):
    """Smooth implicit actuator."""

    cfg: SmoothIdealPDActuatorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: SmoothIdealPDActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # instantiate the delay buffers
        self.delay_alpha = torch.zeros(self._num_envs, self.num_joints, dtype=torch.float, device=self._device)
        self.init_pos = torch.zeros(self._num_envs, self.num_joints, dtype=torch.float, device=self._device)
        self.kp_scale = torch.zeros(self._num_envs, self.num_joints, dtype=torch.float, device=self._device)
        self.kd_scale = torch.zeros(self._num_envs, self.num_joints, dtype=torch.float, device=self._device)
        self.torque_scale = torch.zeros(self._num_envs, self.num_joints, dtype=torch.float, device=self._device)
        # 每个 reset 重采样的 Stribeck 摩擦缩放（域随机化用），默认 1.0 即关闭随机
        self.friction_scale = torch.ones(self._num_envs, self.num_joints, dtype=torch.float, device=self._device)
        self.reset_indices = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        # all of the envs
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        # number of environments (since env_ids can be a slice)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        # set a new random delay for environments in env_ids
        delay_sec = math_utils.sample_uniform(
            lower=self.cfg.min_delay_sec,
            upper=self.cfg.max_delay_sec + self.cfg.control_period,
            size=(num_envs, self.num_joints),
            device=self._device,
        )
        self.kp_scale[env_ids] = math_utils.sample_uniform(
            lower=0.9,
            upper=1.1,
            size=(num_envs, self.num_joints),
            device=self._device,
        )
        self.kd_scale[env_ids] = math_utils.sample_uniform(
            lower=0.9,
            upper=1.1,
            size=(num_envs, self.num_joints),
            device=self._device,
        )
        self.torque_scale[env_ids] = math_utils.sample_uniform(
            lower=0.9,
            upper=1.1,
            size=(num_envs, self.num_joints),
            device=self._device,
        )
        self.friction_scale[env_ids] = math_utils.sample_uniform(
            lower=self.cfg.friction_rand_range[0],
            upper=self.cfg.friction_rand_range[1],
            size=(num_envs, self.num_joints),
            device=self._device,
        )
        self.delay_alpha[env_ids] = self.cfg.control_period / (delay_sec + self.cfg.control_period)
        self.reset_indices[env_ids] = True

    def _stribeck_friction_torque(
        self, joint_vel: torch.Tensor, load: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Stribeck + 库仑 + 黏滞 + 载荷相关摩擦力矩，sign 用 tanh 正则避免零速抖振。

        τ_c_eff = τ_c + μ_load·|load|,  τ_s_eff = τ_s + μ_load·|load|
        τ_f = [τ_c_eff + (τ_s_eff − τ_c_eff)·exp(−(|q̇|/v_s)^δ)]·tanh(q̇/v_ε) + b·q̇

        ``load`` 为鱼眼轴承承载的代理量（着地支撑相电机扭矩大→摩擦增大，模拟"卡"）。
        返回与 ``joint_vel`` 同形状的摩擦力矩（应从电机输出扭矩中扣除）。
        """
        cfg = self.cfg
        tau_s = cfg.stribeck_static_friction
        tau_c = cfg.stribeck_coulomb_friction
        b = cfg.stribeck_viscous_friction
        gain = cfg.friction_load_gain
        # 全为 0 时直接跳过，省去无谓计算
        if tau_s == 0.0 and tau_c == 0.0 and b == 0.0 and gain == 0.0:
            return torch.zeros_like(joint_vel)
        # 载荷相关干摩擦：整条 Stribeck 曲线随 |load| 抬升（着地大扭矩→更卡）
        if gain != 0.0 and load is not None:
            load_fric = gain * torch.abs(load)
            tau_c = tau_c + load_fric
            tau_s = tau_s + load_fric
        v_s = max(cfg.stribeck_velocity, 1e-6)
        v_eps = max(cfg.stribeck_vel_smoothing, 1e-6)
        abs_v = torch.abs(joint_vel)
        coulomb_stribeck = tau_c + (tau_s - tau_c) * torch.exp(-((abs_v / v_s) ** cfg.stribeck_exponent))
        sign_smooth = torch.tanh(joint_vel / v_eps)
        friction = coulomb_stribeck * sign_smooth + b * joint_vel
        return friction * self.friction_scale

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # apply delay based on the delay the model for all the setpoints
        self.init_pos[self.reset_indices] = joint_pos[self.reset_indices]
        self.reset_indices[:] = False
        noise = math_utils.sample_uniform(
            lower=self.cfg.noise_range[0],
            upper=self.cfg.noise_range[1],
            size=(self._num_envs, self.num_joints),
            device=self._device,
        )
        control_action.joint_positions = control_action.joint_positions + noise
        control_action.joint_positions = control_action.joint_positions * self.delay_alpha + self.init_pos * (1 - self.delay_alpha)
        self.init_pos = control_action.joint_positions

        # store approximate torques for reward computation
        error_pos = control_action.joint_positions - joint_pos
        error_vel = control_action.joint_velocities - joint_vel
        self.computed_effort = (self.kp_scale * self.stiffness * error_pos + \
                               self.kd_scale * self.damping * error_vel + \
                               control_action.joint_efforts) * self.torque_scale
        # clip the torques based on the motor limits（电机限幅只作用于主动 PD 扭矩）
        self.applied_effort = self._clip_effort(self.computed_effort)
        # Stribeck 关节摩擦：被动效应，独立于电机限幅，从输出扭矩中扣除
        # load 取限幅后的电机扭矩作为鱼眼轴承承载代理（支撑相大→摩擦增大）
        self.applied_effort = self.applied_effort - self._stribeck_friction_torque(
            joint_vel, load=self.applied_effort
        )
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        # compte actuator model
        return control_action


@configclass
class MiraxImplicitActuatorCfg(ImplicitActuatorCfg):
    """Implicit actuator config with configurable action scale factor."""

    action_scale_factor: float = 0.25
    """Multiplier for action scale: action_scale_factor * effort_limit / stiffness."""


@configclass
class SmoothIdealPDActuatorCfg(IdealPDActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = SmoothIdealPDActuator

    action_scale_factor: float = 0.25
    """Multiplier for action scale: action_scale_factor * effort_limit / stiffness."""

    min_delay_sec: float = 0
    """Minimum seconds with which the actuator command may be delayed. Defaults to 0."""

    max_delay_sec: float = 0
    """Maximum seconds with which the actuator command may be delayed. Defaults to 0."""

    control_period: float = 0.001
    """Control period in seconds. Defaults to 0.001."""

    noise_range: tuple[float, float] = (0.0, 0.0)
    """Noise range for the actuator command. Defaults to 0.0."""

    # ---- Stribeck 关节摩擦（默认全 0 即关闭，不影响现有行为）----
    stribeck_static_friction: float = 0.0
    """静摩擦（stiction）力矩 τ_s [Nm]。低速极限下的摩擦上限，通常 τ_s ≥ τ_c。"""

    stribeck_coulomb_friction: float = 0.0
    """库仑摩擦力矩 τ_c [Nm]。高速段趋于的恒定摩擦。"""

    stribeck_viscous_friction: float = 0.0
    """黏滞摩擦系数 b [Nm·s/rad]，与关节角速度成正比。"""

    stribeck_velocity: float = 0.1
    """Stribeck 特征速度 v_s [rad/s]，决定 τ_s → τ_c 过渡的速度尺度。"""

    stribeck_exponent: float = 2.0
    """Stribeck 指数 δ，常用 1（指数）或 2（高斯型）。"""

    stribeck_vel_smoothing: float = 0.01
    """sign(q̇) 的 tanh 正则速度 v_ε [rad/s]，越小越接近硬 sign，过小会抖振。"""

    friction_load_gain: float = 0.0
    """载荷相关干摩擦增益 μ_load [无量纲, Nm 摩擦/Nm 载荷]。
    着地支撑相电机扭矩大→鱼眼轴承承载大→摩擦按 μ_load·|电机扭矩| 抬升，模拟"卡"。
    0 表示关闭，仅保留速度相关 Stribeck。"""

    friction_rand_range: tuple[float, float] = (1.0, 1.0)
    """每次 reset 对整体摩擦力矩乘的随机缩放区间（域随机化）；(1.0, 1.0) 表示不随机。"""


class DelayedImplicitActuator(ImplicitActuator):
    """Ideal PD actuator with delayed command application.

    This class extends the :class:`IdealPDActuator` class by adding a delay to the actuator commands. The delay
    is implemented using a circular buffer that stores the actuator commands for a certain number of physics steps.
    The most recent actuation value is pushed to the buffer at every physics step, but the final actuation value
    applied to the simulation is lagged by a certain number of physics steps.

    The amount of time lag is configurable and can be set to a random value between the minimum and maximum time
    lag bounds at every reset. The minimum and maximum time lag values are set in the configuration instance passed
    to the class.
    """

    cfg: DelayedImplicitActuatorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: DelayedImplicitActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # instantiate the delay buffers
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        # all of the envs
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        # number of environments (since env_ids can be a slice)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        # set a new random delay for environments in env_ids
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        # set delays
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        # reset buffers
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # apply delay based on the delay the model for all the setpoints
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        #print(control_action.joint_positions)
        # compte actuator model
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedImplicitActuatorCfg(ImplicitActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = DelayedImplicitActuator

    min_delay: int = 0
    """Minimum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""

    max_delay: int = 0
    """Maximum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""
