# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch

from whole_body_tracking.tasks.tracking.mdp.reward_grouping import RewardGroupManager
from whole_body_tracking.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper


class MultiCriticVecEnvWrapper(RslRlVecEnvWrapper):
    """在 Isaac Lab env 上按奖励项分组，返回 shape ``(num_envs, num_groups)`` 的 reward。"""

    def __init__(
        self,
        env,
        reward_groups: dict,
        group_weights: dict | None = None,
        clip_actions: float | None = None,
    ):
        super().__init__(env, clip_actions=clip_actions)
        self.reward_group_manager = RewardGroupManager(reward_groups, group_weights)
        self._group_idx = {name: i for i, name in enumerate(self.reward_group_manager.group_names)}
        print(f"[MultiCriticVecEnvWrapper] groups={self.reward_group_manager.group_names}")

    def _compute_grouped_rewards(self) -> torch.Tensor:
        mgr = self.reward_group_manager
        grouped = torch.zeros((self.num_envs, mgr.num_groups), device=self.device)
        rm = self.unwrapped.reward_manager
        dt = self.unwrapped.step_dt
        step_r = rm._step_reward
        for term_idx, term_name in enumerate(rm.active_terms):
            weighted_value = step_r[:, term_idx] * dt
            gname = mgr.get_reward_group(term_name)
            if gname is not None:
                grouped[:, self._group_idx[gname]] += weighted_value
            else:
                fallback = mgr.group_names[0]
                print(f"[MultiCritic] 警告: 奖励项 '{term_name}' 未配置分组，已并入 {fallback}")
                grouped[:, self._group_idx[fallback]] += weighted_value
        return grouped

    def step(self, actions: torch.Tensor):
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs_dict, _, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)
        obs = obs_dict["policy"]
        extras["observations"] = obs_dict
        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        grouped_rewards = self._compute_grouped_rewards()
        return obs, grouped_rewards, dones, extras
