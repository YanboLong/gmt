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
        self.delay_alpha[env_ids] = self.cfg.control_period / (delay_sec + self.cfg.control_period)
        self.reset_indices[env_ids] = True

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
        # clip the torques based on the motor limits
        self.applied_effort = self._clip_effort(self.computed_effort)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        # compte actuator model
        return control_action


@configclass
class SmoothIdealPDActuatorCfg(IdealPDActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = SmoothIdealPDActuator

    min_delay_sec: float = 0
    """Minimum seconds with which the actuator command may be delayed. Defaults to 0."""

    max_delay_sec: float = 0
    """Maximum seconds with which the actuator command may be delayed. Defaults to 0."""

    control_period: float = 0.001
    """Control period in seconds. Defaults to 0.001."""

    noise_range: tuple[float, float] = (0.0, 0.0)
    """Noise range for the actuator command. Defaults to 0.0."""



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
