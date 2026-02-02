# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from whole_body_tracking.rsl_rl.utils import resolve_nn_activation

class MLPBlock(nn.Module):
    """MLP Mixer的基本块"""
    def __init__(self, hidden_dim: int, seq_len: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # Token Mixing MLP (混合不同时间步的信息)
        self.token_mixing = nn.Sequential(
            nn.Linear(seq_len, int(seq_len * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(seq_len * mlp_ratio), seq_len)
        )
        
        # Channel Mixing MLP (混合不同模态的信息)
        self.channel_mixing = nn.Sequential(
            nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, hidden_dim)
        x = x + self.token_mixing(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.channel_mixing(self.norm2(x))
        return x

class MLPMixer(nn.Module):
    def __init__(self, 
                input_dim: int,
                seq_len: int,
                hidden_dim: int, 
                num_blocks: int = 2,
                mlp_ratio: float = 4.0):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.mlp_ratio = mlp_ratio

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.mixer_blocks = nn.Sequential(*[MLPBlock(hidden_dim, seq_len, mlp_ratio) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入投影
        x = self.input_proj(x)  # (batch_size, seq_len, hidden_dim)
        
        # MLP-Mixer处理
        x = self.mixer_blocks(x)  # (batch_size, seq_len, hidden_dim)
        
        # 池化 (压缩时间维度) - 直接在序列维度上取平均
        x = x.mean(dim=1)  # (batch_size, hidden_dim)

        return x

class DHActorCritic(nn.Module):
    """
    Multi-Critic Actor-Critic架构，支持对不同奖励组使用不同的critic网络
    """
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        num_critics,
        num_est_state,
        num_long_history,
        num_short_history,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        state_estimator_hidden_dims=[256, 128, 64],
        #long history state estimator
        kernel_size=[6, 4],
        filter_size=[32, 16],
        stride_size=[3, 2],
        lh_output_dim=64,
        use_batch_norm=False,  # 是否在 CNN 中使用 BatchNorm

        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        if kwargs:
            print(
                "DHActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()
        self.use_cnn = True #使用MLP-Mixer 真机部署站立会晃动 使用CNN不会晃动
        activation = resolve_nn_activation(activation)

        self.time_steps = num_long_history    # 66个时间步
        num_proprio_obs = num_actor_obs // num_long_history
        self.num_proprio_obs = num_proprio_obs
        self.es_state_dim = num_est_state
        num_proprio_obs_short = num_proprio_obs * num_short_history

        mlp_input_dim_a = num_proprio_obs_short + lh_output_dim + num_est_state
        

        mlp_input_dim_c = num_critic_obs
        
        # Policy网络 (单个actor)
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation)
        for layer_index in range(len(actor_hidden_dims)):
            if layer_index == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                actor_layers.append(activation)
        self.actor = nn.Sequential(*actor_layers)
        print(f"Actor MLP: {self.actor}")

        # 共享特征提取网络 (trunk)
        shared_layers = []
        input_dim = mlp_input_dim_c
        for i, hidden_dim in enumerate(critic_hidden_dims):
            shared_layers.append(nn.Linear(input_dim, hidden_dim))
            # 只有非最后一层才加激活函数
            if i < len(critic_hidden_dims) - 1:
                shared_layers.append(activation)
            input_dim = hidden_dim

        
        self.shared_trunk = nn.Sequential(*shared_layers)
        print(f"Critic Trunk MLPs: {self.shared_trunk}")
        # 多个独立的输出头
        self.critic_heads = nn.ModuleList()
        head_hidden_dims=[128]
        for _ in range(num_critics):
            head_layers = []
            head_input_dim = critic_hidden_dims[-1]
            
            # 每个head的隐藏层
            for hidden_dim in head_hidden_dims:
                head_layers.extend([
                    nn.Linear(head_input_dim, hidden_dim),
                    activation
                ])
                head_input_dim = hidden_dim
            
            # 输出层
            head_layers.append(nn.Linear(head_input_dim, 1))
            
            self.critic_heads.append(nn.Sequential(*head_layers))
        
        print(f"Critic Heads MLPs: {self.critic_heads}")
        
        if self.use_cnn:
            #define long_history CNN
            long_history_layers = []
            #define long_history 2D CNN for robot multimodal sensor data
            
            in_channels = self.num_proprio_obs
            cnn_output_dim = self.time_steps  # 初始序列长度应该是时间步数，不是特征维度
            for out_channels, k_size, s_size in zip(filter_size, kernel_size, stride_size):
                long_history_layers.append(nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=k_size, stride=s_size))
                if use_batch_norm:
                    long_history_layers.append(nn.BatchNorm1d(out_channels))
                long_history_layers.append(nn.ReLU())
                cnn_output_dim = (cnn_output_dim - k_size) // s_size + 1
                in_channels = out_channels
            cnn_output_dim *= out_channels
            print(f"final cnn_output_dim: {cnn_output_dim}")

            long_history_layers.append(nn.Flatten())
            long_history_layers.append(nn.Linear(cnn_output_dim, lh_output_dim))
            self.long_history = nn.Sequential(*long_history_layers)
            print(f"long_history CNN: {self.long_history}")
        else :
            self.long_history_mixer = MLPMixer(
                input_dim=num_proprio_obs,
                seq_len=num_long_history,
                hidden_dim=lh_output_dim,
                num_blocks=2,
                mlp_ratio=4.0
            )
            print(f"long_history_mixer: {self.long_history_mixer}")

        #define state_estimator MLP (Decoder)
        # 改进：使用CNN输出的64维特征作为输入，作为解码器重建隐态
        self.num_short_obs = num_short_history * self.num_proprio_obs
        state_estimator_input_dim = lh_output_dim  # 使用CNN输出的64维特征
        state_estimator_layers = []
        state_estimator_layers.append(nn.Linear(state_estimator_input_dim, state_estimator_hidden_dims[0]))
        state_estimator_layers.append(activation)
        for l in range(len(state_estimator_hidden_dims)):
            if l == len(state_estimator_hidden_dims) - 1:
                state_estimator_layers.append(nn.Linear(state_estimator_hidden_dims[l], num_est_state))
            else:
                state_estimator_layers.append(nn.Linear(state_estimator_hidden_dims[l], state_estimator_hidden_dims[l + 1]))
                state_estimator_layers.append(activation)
        self.state_estimator = nn.Sequential(*state_estimator_layers)
        print(f"state_estimator Decoder: {self.state_estimator}")
        
        # 添加重构解码器，用于监督CNN编码器学习更好的表示
        # 重构解码器：从压缩特征重构原始观测序列
        decoder_hidden_dims = [128, 256, 512]
        decoder_layers = []
        decoder_input_dim = lh_output_dim
        for hidden_dim in decoder_hidden_dims:
            decoder_layers.append(nn.Linear(decoder_input_dim, hidden_dim))
            decoder_layers.append(activation)
            decoder_input_dim = hidden_dim
        # 输出层：重构原始观测序列 (time_steps * num_proprio_obs)
        decoder_layers.append(nn.Linear(decoder_input_dim, self.num_proprio_obs))
        self.reconstruction_decoder = nn.Sequential(*decoder_layers)
        print(f"reconstruction_decoder: {self.reconstruction_decoder}")
        
        self.state_estimator_cache = None
        self.compressed_long_history_cache = None
        # Action noise
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")

        # Action distribution (populated in update_distribution)
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args(False)

    @staticmethod
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        # compute mean
        mean = self.actor(observations)
        # compute standard deviation
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        # create distribution
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        short_history = observations[...,-self.num_short_obs:]
        x = observations.view(-1, self.time_steps, self.num_proprio_obs)
        if self.use_cnn:
            x = x.transpose(1, 2) # 转置后形状变为 (batch_size, num_proprio_obs, num_long_history)
            self.compressed_long_history_cache = self.long_history(x)
        else:
            self.compressed_long_history_cache = self.long_history_mixer(x)
        # 改进：状态估计器使用CNN压缩特征作为输入（编码器-解码器架构）
        self.state_estimator_cache = self.state_estimator(self.compressed_long_history_cache)
        actor_obs = torch.cat((short_history, self.state_estimator_cache, self.compressed_long_history_cache),dim=-1)
        self.update_distribution(actor_obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        short_history = observations[...,-self.num_short_obs:]
        x = observations.view(-1, self.time_steps, self.num_proprio_obs)
        if self.use_cnn:
            x = x.transpose(1, 2) # 转置后形状变为 (batch_size, num_proprio_obs, num_long_history)
            compressed_long_history = self.long_history(x)
        else:
            compressed_long_history = self.long_history_mixer(x)
        est_state = self.state_estimator(compressed_long_history)
        # 改进：状态估计器使用CNN压缩特征作为输入（编码器-解码器架构）
        actor_obs = torch.cat((short_history, est_state, compressed_long_history),dim=-1)
        actions_mean = self.actor(actor_obs)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        """
        评估所有critic网络并返回加权平均值
        """
        shared_features = self.shared_trunk(critic_observations)
        values= torch.concat([critic_head(shared_features) for critic_head in self.critic_heads], dim=-1)
        #values = torch.concat([critic(critic_observations) for critic in self.critics], dim=-1)
        return values
    
    def compute_reconstruction_loss(self, observations, next_observations, critic_observations, recons_weight=0.1):
        """
        计算重构/预测损失，用于监督CNN编码器学习更好的表示
        
        如果 predict_next=True，解码器预测 t+1 时刻的观测，隐式学习动力学信息
        如果 predict_next=False，解码器重构当前时刻的观测
        
        Args:
            observations: 当前时刻观测 (batch_size, num_actor_obs)
            next_observations: 下一时刻观测 (batch_size, num_actor_obs)，如果 predict_next=True 则必需
            recons_weight: 损失的权重
            predict_next: 是否预测下一时刻（学习动力学）还是重构当前时刻
            
        Returns:
            loss: 重构/预测损失（标量）
        """
        # 获取当前时刻的长期历史观测
        x = observations.view(-1, self.time_steps, self.num_proprio_obs)
        
        
        # 编码：压缩特征（从当前时刻的历史观测中提取特征）
        if self.use_cnn:
            x = x.transpose(1, 2)  # (batch_size, num_proprio_obs, time_steps)
            compressed_features = self.long_history(x) 
        else:
            compressed_features = self.long_history_mixer(x)
        est_state = self.state_estimator(compressed_features)
        predicted_next = self.reconstruction_decoder(compressed_features)
        # 目标值：使用 detach() 确保不参与梯度计算，节省内存
        decoded_target = next_observations[:, -self.num_proprio_obs:].detach()  # (batch_size, num_proprio_obs)
        ref_state = critic_observations[:, -self.es_state_dim:].detach()  # (batch_size, es_state_dim)
        
        # 计算预测损失（MSE）
        est_loss = torch.nn.functional.mse_loss(est_state, ref_state, reduction='mean')
        loss = torch.nn.functional.mse_loss(predicted_next, decoded_target, reduction='mean')
        
        return recons_weight * loss , est_loss

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the multi-critic actor-critic model.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict match the keys returned by this
                           module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training.
        """
        super().load_state_dict(state_dict, strict=strict)
        return True