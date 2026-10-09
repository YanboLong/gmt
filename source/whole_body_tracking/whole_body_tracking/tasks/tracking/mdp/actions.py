"""Custom action terms for tracking tasks."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions import JointAction
from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class MotionOffsetJointPositionAction(JointAction):
    """Joint position action that uses the motion command's reference joint_pos as offset each step.

    Unlike JointPositionAction with use_default_offset=True (fixed offset from default pose),
    this uses the motion's current reference joint positions as offset, so the policy outputs
    residual/delta relative to the reference pose that changes every step.

    Formula: target_joint_pos = action * scale + motion_command.joint_pos
    """

    cfg: MotionOffsetJointPositionActionCfg

    def __init__(self, cfg: MotionOffsetJointPositionActionCfg, env: ManagerBasedEnv):
        # Offset is overridden per-step in process_actions; parent uses offset=0 from cfg default
        super().__init__(cfg, env)
        self._command_name = cfg.command_name
        self._offset = self._asset.data.default_joint_pos.torch[:, self._joint_ids].clone()
        
    def process_actions(self, actions: torch.Tensor):
        """Use motion reference joint_pos as offset each step."""
        self._raw_actions[:] = actions
        # Get offset from motion command (reference pose at current timestep)
        command = self._env.command_manager.get_term(self._command_name)
        offset = command.joint_pos[:, self._joint_ids].to(self.device)
        # processed = raw * scale + offset
        self._processed_actions = self._raw_actions * self._scale + offset
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1]
            )

    def apply_actions(self):
        self._asset.actuators.target_command.set_position_index(
            value=self.processed_actions, joint_ids=self._joint_ids
        )


@configclass
class MotionOffsetJointPositionActionCfg(JointActionCfg):
    """Configuration for joint position action with motion reference as per-step offset."""

    class_type: type[ActionTerm] = MotionOffsetJointPositionAction

    command_name: str = "motion"
    """Name of the command term that provides joint_pos as offset (e.g. MotionCommand)."""
