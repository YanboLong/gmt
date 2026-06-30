# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch


class RewardGroupManager:
    """奖励分组管理器，负责将奖励按功能分组并计算各组奖励"""

    def __init__(self, reward_groups: dict, group_weights: dict = None):
        """
        初始化奖励分组管理器

        Args:
            reward_groups: 奖励分组配置，格式为 {group_name: [reward_names]}
            group_weights: 各组权重，格式为 {group_name: weight}
        """
        self.reward_groups = reward_groups
        self.group_names = list(reward_groups.keys())
        self.num_groups = len(self.group_names)

        self.reward_to_group = {}
        for group_name, reward_names in reward_groups.items():
            for reward_name in reward_names:
                self.reward_to_group[reward_name] = group_name

        if group_weights is None:
            self.group_weights = {group: 1.0 / self.num_groups for group in self.group_names}
        else:
            self.group_weights = group_weights

        print("奖励分组管理器初始化:")
        print(f"  分组配置: {self.reward_groups}")
        print(f"  组权重: {self.group_weights}")
        print(f"  奖励映射: {self.reward_to_group}")

    def group_rewards(self, reward_dict: dict) -> dict:
        """将奖励按组分类。"""
        grouped_rewards = {group: None for group in self.group_names}

        for reward_name, reward_tensor in reward_dict.items():
            group_name = self.reward_to_group.get(reward_name)
            if group_name is not None:
                if grouped_rewards[group_name] is None:
                    grouped_rewards[group_name] = reward_tensor.clone()
                else:
                    grouped_rewards[group_name] += reward_tensor
            else:
                print(f"警告: 奖励 '{reward_name}' 没有分组，将添加到第一个组")
                first_group = self.group_names[0]
                if grouped_rewards[first_group] is None:
                    grouped_rewards[first_group] = reward_tensor.clone()
                else:
                    grouped_rewards[first_group] += reward_tensor

        for group_name in self.group_names:
            if grouped_rewards[group_name] is None:
                sample_reward = list(reward_dict.values())[0]
                grouped_rewards[group_name] = torch.zeros_like(sample_reward)

        return grouped_rewards

    def compute_weighted_reward(self, grouped_rewards: dict) -> torch.Tensor:
        """计算加权总奖励。"""
        weighted_reward = None

        for group_name, group_reward in grouped_rewards.items():
            weight = self.group_weights[group_name]
            weighted_group_reward = weight * group_reward

            if weighted_reward is None:
                weighted_reward = weighted_group_reward.clone()
            else:
                weighted_reward += weighted_group_reward

        return weighted_reward

    def get_reward_group(self, reward_name: str) -> str | None:
        """获取奖励项所属的组。"""
        return self.reward_to_group.get(reward_name)

    def get_group_statistics(self, grouped_rewards: dict) -> dict:
        """获取各组奖励的统计信息。"""
        stats = {}

        for group_name, group_reward in grouped_rewards.items():
            if group_reward is not None:
                stats[group_name] = {
                    "mean": group_reward.mean().item(),
                    "std": group_reward.std().item(),
                    "min": group_reward.min().item(),
                    "max": group_reward.max().item(),
                    "weight": self.group_weights[group_name],
                }
            else:
                stats[group_name] = {
                    "mean": 0.0,
                    "std": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                    "weight": self.group_weights[group_name],
                }

        return stats


def get_tracking_reward_groups():
    """Whole-body tracking 任务：跟踪奖励 vs 正则化惩罚。"""
    return {
        "tracking": [
            "motion_global_anchor_pos",
            "motion_global_anchor_ori",
            "motion_body_pos",
            "motion_body_ori",
            "motion_body_lin_vel",
            "motion_body_ang_vel",
            "tracking_vr_5point_local",
            "motion_global_body_pos",
            "motion_global_body_ori",
            "motion_feet_lin_vel",
            "motion_feet_ang_vel",
            "motion_joint_pos",
        ],
        "regularization": [
            "action_rate_l2",
            "action_high_freq_l2",
            "joint_limit",
            "joint_acc_l2",
            "feet_acc",
            "anti_shake_ang_vel",
            "foot_sliding_penalty",
            "undesired_contacts",
            "joint_torques_l2",
            "ankle_joint_torques_l2",
            "applied_torque_limits",
            "knee_negative_power_penalty",
            "anchor_height_error_penalty",
            "contact_forces",
        ],
    }


def get_tracking_group_weights():
    """Tracking 多头 critic 组权重（用于合成 policy advantage）。"""
    return {
        "tracking": 1.0,
        "regularization": 0.4,
    }
