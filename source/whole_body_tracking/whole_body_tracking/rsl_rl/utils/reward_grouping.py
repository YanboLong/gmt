# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import Dict, List, Any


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
        
        # 创建奖励到组的映射
        self.reward_to_group = {}
        for group_name, reward_names in reward_groups.items():
            for reward_name in reward_names:
                self.reward_to_group[reward_name] = group_name
        
        # 设置组权重
        if group_weights is None:
            self.group_weights = {group: 1.0 / self.num_groups for group in self.group_names}
        else:
            self.group_weights = group_weights
            
        print(f"奖励分组管理器初始化:")
        print(f"  分组配置: {self.reward_groups}")
        print(f"  组权重: {self.group_weights}")
        print(f"  奖励映射: {self.reward_to_group}")
    
    def group_rewards(self, reward_dict: dict) -> dict:
        """
        将奖励按组分类
        
        Args:
            reward_dict: 原始奖励字典 {reward_name: reward_tensor}
            
        Returns:
            grouped_rewards: 分组后的奖励 {group_name: group_reward_tensor}
        """
        grouped_rewards = {group: None for group in self.group_names}
        
        for reward_name, reward_tensor in reward_dict.items():
            group_name = self.reward_to_group.get(reward_name)
            if group_name is not None:
                if grouped_rewards[group_name] is None:
                    grouped_rewards[group_name] = reward_tensor.clone()
                else:
                    grouped_rewards[group_name] += reward_tensor
            else:
                # 如果奖励没有分组，加入第一个组或创建默认组
                print(f"警告: 奖励 '{reward_name}' 没有分组，将添加到第一个组")
                first_group = self.group_names[0]
                if grouped_rewards[first_group] is None:
                    grouped_rewards[first_group] = reward_tensor.clone()
                else:
                    grouped_rewards[first_group] += reward_tensor
        
        # 确保所有组都有值（即使是0）
        for group_name in self.group_names:
            if grouped_rewards[group_name] is None:
                # 创建零张量，形状与其他奖励相同
                sample_reward = list(reward_dict.values())[0]
                grouped_rewards[group_name] = torch.zeros_like(sample_reward)
        
        return grouped_rewards
    
    def compute_weighted_reward(self, grouped_rewards: dict) -> torch.Tensor:
        """
        计算加权总奖励
        
        Args:
            grouped_rewards: 分组奖励 {group_name: group_reward_tensor}
            
        Returns:
            weighted_reward: 加权总奖励张量
        """
        weighted_reward = None
        
        for group_name, group_reward in grouped_rewards.items():
            weight = self.group_weights[group_name]
            weighted_group_reward = weight * group_reward
            
            if weighted_reward is None:
                weighted_reward = weighted_group_reward.clone()
            else:
                weighted_reward += weighted_group_reward
        
        return weighted_reward
    
    def get_reward_group(self, reward_name: str) -> str:
        """
        获取奖励项所属的组
        
        Args:
            reward_name: 奖励项名称
            
        Returns:
            group_name: 组名称，如果没找到则返回None
        """
        return self.reward_to_group.get(reward_name)
    
    def get_group_statistics(self, grouped_rewards: dict) -> dict:
        """
        获取各组奖励的统计信息
        
        Args:
            grouped_rewards: 分组奖励 {group_name: group_reward_tensor}
            
        Returns:
            stats: 统计信息字典
        """
        stats = {}
        
        for group_name, group_reward in grouped_rewards.items():
            if group_reward is not None:
                stats[group_name] = {
                    'mean': group_reward.mean().item(),
                    'std': group_reward.std().item(),
                    'min': group_reward.min().item(),
                    'max': group_reward.max().item(),
                    'weight': self.group_weights[group_name]
                }
            else:
                stats[group_name] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'min': 0.0,
                    'max': 0.0,
                    'weight': self.group_weights[group_name]
                }
        
        return stats


def get_default_reward_groups():
    """获取默认的奖励分组配置 - 优化后的平衡分组"""
    return {
        "velocity_tracking": [
            # 核心速度跟踪
            "track_lin_vel_xy_base_exp",
            "track_ang_vel_z_base_exp", 
            "angular_vel_tracking",
            "low_speed",
            # 速度相关惩罚
            "lin_vel_z_l2",
            "ang_vel_xy_l2",
            "torso_pitch_link_flat",
            "feet_parallel",
            "feet_knee_y_distance_diff_simple",
        ],
        "energy_safety": [
            # 能耗相关
            "energy",
            "joint_acc_l2",
            "action_rate_l2", 
            # 安全限制
            "joint_pos_limits",
            "joint_vel_limits",
            # 接触力安全 (从gait移入)
            "feet_contact_forces",
            "is_terminated",
            "torque_out_of_limits",
            "undesired_contacts",
            "waist_yaw_balance"
        ],
        # "posture_stability": [
        #     # 基础姿态 (从gait移入关键项)
        #     "base_orientation",
        #     "base_acc",
        #     # 关节姿态 (从gait移入)
        #     "default_joint_pos",  # 从gait移入
        #     "standing_posture_reward",  # 从gait移入
        #     # 身体稳定性
        #     "feet_knee_y_distance_diff_simple",
        #     # 支撑稳定性
        #     "feet_parallel", 
        #     "feet_air_time",
        #     "stride_length_reward",
        # ]
    }


def get_default_group_weights():
    """获取默认的组权重配置"""
    return {
        "velocity_tracking": 2.0,  # 速度跟随最重要
        "energy_safety": 0.4,         # 提高能耗安全权重 (从0.6->0.8)
        # "posture_stability": 0.8     # 提高姿态稳定权重 (从0.7->1.0)
    }