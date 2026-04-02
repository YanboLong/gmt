# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SONIC-style actor-critic: single robot-motion encoder path (E_r) + FSQ token + deep gated MLP policy.

与 ``TransformerActorCritic`` 保持相同的观测拼接与对外接口（``update_distribution`` / ``act`` / ``act_inference`` / ``evaluate``），
便于在配置中互换。

网络宽度与深度对齐 SONIC 论文 Table 3：
  - **Robot motion encoder**（仅一路）: hidden [2048, 1024, 512, 512]，再接 FSQ 得到 ``token_dim`` 维 universal token。
  - **Policy / 控制解码器** 𝒟_c: hidden [2048, 2048, 1024, 1024, 512, 512]，输出动作均值。
  - **Robot motion 解码器** 𝒟_r（辅助训练，Table 3 Decoder refs）: hidden [2048, 1024, 512, 512]，将 token 重构为与
    encoder 输入同维的展平命令 ĝ_r；训练目标为论文中的 L_recon 项 ‖𝒟_r(z_r)−g_r‖²（仅 robot 一路时只保留此项）。

门控形式与 NVIDIA 导出的 SONIC ONNX 一致：每层 ``h = Linear(x); y = h * sigmoid(h)``（末层线性前不再乘门控）。
FSQ 采用有限级标量量化 + STE，对应论文中的 vector quantizer（实现为逐维 round，训练可导）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from whole_body_tracking.rsl_rl.utils import resolve_nn_activation


def _sonic_gated_linear(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    """h = W x + b; return h * sigmoid(h) — matches Gemm + Sigmoid + Mul in SONIC ONNX."""
    h = linear(x)
    return h * torch.sigmoid(h)


class FiniteScalarQuantizeSTE(nn.Module):
    """逐维 FSQ：将每维限制在 [-1, 1] 后映射到 ``num_levels`` 个离散级，前向量化、反向 STE。

    对应论文中 FSQ 的离散瓶颈；``num_levels`` 即每维量化级数 L_z。
    """

    def __init__(self, dim: int, num_levels: int = 8) -> None:
        super().__init__()
        if num_levels < 2:
            raise ValueError("num_levels must be >= 2")
        self.dim = dim
        self.num_levels = num_levels

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (batch, dim)
        z = torch.tanh(z)
        half = (self.num_levels - 1) * 0.5
        z_scaled = z * half
        z_q = torch.round(z_scaled).clamp(-half, half) / half
        return z + (z_q - z).detach()


class SonicRobotMotionEncoder(nn.Module):
    """单路 robot motion 编码器 E_r：MLP [2048,1024,512,512] + 线性到 pre_token + FSQ。

    输入为命令窗口 ``(batch, window_len, cmd_dim)``，内部展平为 (batch, window_len * cmd_dim)。
    """

    def __init__(
        self,
        cmd_flat_dim: int,
        token_dim: int = 64,
        num_levels: int = 8,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        h1, h2, h3, h4 = 2048, 1024, 512, 512
        self.fc1 = nn.Linear(cmd_flat_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        self.fc4 = nn.Linear(h3, h4)
        self.fc_out = nn.Linear(h4, token_dim)
        self.quantizer = FiniteScalarQuantizeSTE(token_dim, num_levels=num_levels)

    def forward(self, cmd_window: torch.Tensor) -> torch.Tensor:
        x = cmd_window.reshape(cmd_window.shape[0], -1)
        x = _sonic_gated_linear(x, self.fc1)
        x = _sonic_gated_linear(x, self.fc2)
        x = _sonic_gated_linear(x, self.fc3)
        x = _sonic_gated_linear(x, self.fc4)
        z = self.fc_out(x)
        return self.quantizer(z)


class SonicControlDecoder(nn.Module):
    """控制解码器（策略体）：宽度 [2048,2048,1024,1024,512,512] + 输出层。

    输入为拼接后的观测向量（本体历史展平 + 可选 extra + FSQ token）。
    """

    def __init__(self, in_dim: int, num_actions: int) -> None:
        super().__init__()
        h = [2048, 2048, 1024, 1024, 512, 512]
        self.fc1 = nn.Linear(in_dim, h[0])
        self.fc2 = nn.Linear(h[0], h[1])
        self.fc3 = nn.Linear(h[1], h[2])
        self.fc4 = nn.Linear(h[2], h[3])
        self.fc5 = nn.Linear(h[3], h[4])
        self.fc6 = nn.Linear(h[4], h[5])
        self.fc_out = nn.Linear(h[5], num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _sonic_gated_linear(x, self.fc1)
        x = _sonic_gated_linear(x, self.fc2)
        x = _sonic_gated_linear(x, self.fc3)
        x = _sonic_gated_linear(x, self.fc4)
        x = _sonic_gated_linear(x, self.fc5)
        x = _sonic_gated_linear(x, self.fc6)
        return self.fc_out(x)


class SonicMotionReferenceDecoder(nn.Module):
    """机器人运动解码器 𝒟_r（SONIC Table 3「Decoder (refs)」）。

    将 universal token z 映射回机器人运动指令 ĝ_r（展平维度 ``cmd_window_flat_dim``），
    用于辅助损失 L_recon = MSE(𝒟_r(z), g_r)。隐藏层 [2048, 1024, 512, 512]，门控与 𝒟_c 一致。
    """

    def __init__(self, token_dim: int, cmd_flat_dim: int) -> None:
        super().__init__()
        h1, h2, h3, h4 = 2048, 1024, 512, 512
        self.fc1 = nn.Linear(token_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        self.fc4 = nn.Linear(h3, h4)
        self.fc_out = nn.Linear(h4, cmd_flat_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = _sonic_gated_linear(z, self.fc1)
        x = _sonic_gated_linear(x, self.fc2)
        x = _sonic_gated_linear(x, self.fc3)
        x = _sonic_gated_linear(x, self.fc4)
        return self.fc_out(x)


class SonicRobotMotionActorCritic(nn.Module):
    """SONIC 单路 robot motion 跟踪策略 + 独立 Critic MLP。

    Actor 观测布局与 ``TransformerActorCritic`` 一致（展平向量）：
        [proprio_history (history_length * proprio_dim)
         | motion_command_window (cmd_window_len * cmd_per_frame_dim)
         | optional tail ``other_obs`` 当 num_actor_obs 更大时]

    与 Transformer 版的差异：
        - 命令侧不再使用 CommandEncoder/Cross-Attention，而使用 **SONIC Table 3 的 E_r 式 MLP + FSQ**。
        - 本体侧不再使用 CNN/Transformer 历史编码器；**展平 proprio 历史** 与 **token** 直接送入控制解码器
          （与 SONIC 部署中 ``obs_dict`` 为大向量 + MLP 的做法一致）。
    """

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        proprio_dim: int = 93,
        history_length: int = 10,
        cmd_per_frame_dim: int = 38,
        cmd_window_len: int = 21,
        token_dim: int = 64,
        fsq_num_levels: int = 8,
        critic_hidden_dims: list[int] | None = None,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        enable_motion_reconstruction: bool = True,
        diag_std_min: float = 1e-3,
        diag_std_max: float = 0.5,
        **kwargs,
    ) -> None:
        if kwargs:
            print(
                "SonicRobotMotionActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        activation_fn = resolve_nn_activation(activation)
        critic_hidden_dims = critic_hidden_dims or [256, 256, 256]

        self.proprio_dim = proprio_dim
        self.history_length = history_length
        self.cmd_per_frame_dim = cmd_per_frame_dim
        self.cmd_window_len = cmd_window_len
        self.token_dim = token_dim
        self.enable_motion_reconstruction = enable_motion_reconstruction
        self.diag_std_min = float(diag_std_min)
        self.diag_std_max = float(diag_std_max)

        self.proprio_history_dim = history_length * proprio_dim
        self.cmd_window_flat_dim = cmd_window_len * cmd_per_frame_dim
        expected_actor_obs = self.proprio_history_dim + self.cmd_window_flat_dim

        if num_actor_obs != expected_actor_obs:
            print(
                f"[SonicRobotMotionActorCritic] WARNING: num_actor_obs={num_actor_obs} != "
                f"expected={expected_actor_obs} (proprio_history={self.proprio_history_dim} + "
                f"cmd_window={self.cmd_window_flat_dim}). Treating extra dims as other_obs."
            )

        self.robot_encoder = SonicRobotMotionEncoder(
            cmd_flat_dim=self.cmd_window_flat_dim,
            token_dim=token_dim,
            num_levels=fsq_num_levels,
        )

        policy_in_dim = self.proprio_history_dim +  token_dim
        self.actor = SonicControlDecoder(policy_in_dim, num_actions)

        self.motion_ref_decoder: SonicMotionReferenceDecoder | None
        if enable_motion_reconstruction:
            self.motion_ref_decoder = SonicMotionReferenceDecoder(
                token_dim=token_dim,
                cmd_flat_dim=self.cmd_window_flat_dim,
            )
        else:
            self.motion_ref_decoder = None

        critic_layers: list[nn.Module] = []
        prev_dim = num_critic_obs
        for hidden_dim in critic_hidden_dims:
            critic_layers.append(nn.Linear(prev_dim, hidden_dim))
            critic_layers.append(activation_fn)
            prev_dim = hidden_dim
        critic_layers.append(nn.Linear(prev_dim, 1))
        self.critic = nn.Sequential(*critic_layers)

        total_params = sum(p.numel() for p in self.parameters())
        enc_params = sum(p.numel() for p in self.robot_encoder.parameters())
        act_params = sum(p.numel() for p in self.actor.parameters())
        cri_params = sum(p.numel() for p in self.critic.parameters())
        dec_r_params = (
            sum(p.numel() for p in self.motion_ref_decoder.parameters())
            if self.motion_ref_decoder is not None
            else 0
        )

        print("=" * 60)
        print("SonicRobotMotionActorCritic (robot-motion path only, Table 3 widths)")
        print("=" * 60)
        print(f"  Robot encoder: cmd_flat={self.cmd_window_flat_dim} → FSQ token_dim={token_dim}, L={fsq_num_levels}")
        if self.motion_ref_decoder is not None:
            print(f"  Motion ref decoder D_r: token_dim={token_dim} → cmd_flat={self.cmd_window_flat_dim} [2048,1024,512,512]")
        print(f"  Policy MLP in_dim={policy_in_dim} → {num_actions}")
        print(f"  Critic: {num_critic_obs} → {critic_hidden_dims} → 1")
        print("-" * 60)
        print(
            f"  Params — robot_enc: {enc_params:,}  motion_dec: {dec_r_params:,}  actor: {act_params:,}  "
            f"critic: {cri_params:,}  total: {total_params:,}"
        )
        print("=" * 60)

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown noise_std_type: {noise_std_type}")

        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    def _split_obs(self, observations: torch.Tensor):
        """与 TransformerActorCritic 相同的切分方式。"""
        idx = 0
        proprio_flat = observations[:, idx : idx + self.proprio_history_dim]
    
        idx += self.proprio_history_dim
        cmd_flat = observations[:, idx : idx + self.cmd_window_flat_dim]
        return proprio_flat, cmd_flat

    def encode_robot_motion_token(self, cmd_window: torch.Tensor) -> torch.Tensor:
        """z = FSQ(E_r(g_r))，供自定义 loss（如 L_token / L_cycle）使用。"""
        return self.robot_encoder(cmd_window)

    def decode_robot_motion_command(self, z: torch.Tensor) -> torch.Tensor:
        """ĝ_r = 𝒟_r(z)，形状 ``(B, cmd_window_flat_dim)``。"""
        if self.motion_ref_decoder is None:
            raise RuntimeError("motion_ref_decoder disabled (enable_motion_reconstruction=False)")
        return self.motion_ref_decoder(z)

    def motion_reconstruction_loss(self, observations: torch.Tensor) -> torch.Tensor:
        """L_recon 的单路项：mean(‖𝒟_r(z_r) − g_r‖²)（batch 上 MSE）。"""
        if self.motion_ref_decoder is None:
            return observations.new_zeros(())
        _, cmd_window = self._split_obs(observations)
        cmd_flat = cmd_window.reshape(cmd_window.shape[0], -1)
        z = self.robot_encoder(cmd_window)
        pred = self.motion_ref_decoder(z)
        return F.mse_loss(pred, cmd_flat)

    def _encode(self, observations: torch.Tensor) -> torch.Tensor:
        proprio_flat, cmd_flat = self._split_obs(observations)
        token = self.robot_encoder(cmd_flat)
        parts = [proprio_flat, token]
        return torch.cat(parts, dim=-1)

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

    def update_distribution(self, observations: torch.Tensor):
        actor_input = self._encode(observations)
        mean = self.actor(actor_input)
        # 对角 std 为无界 Parameter 时，Adam 可能在 step 与 clamp 之间把 std 更新为负/NaN；
        # Normal.sample 要求 std>=0，此处前向必须钳在合法区间（与 SONIC Table 4 一致时可设 1e-3~0.5）。
        if self.noise_std_type == "scalar":
            std = self.std.clamp(min=self.diag_std_min, max=self.diag_std_max).expand_as(mean)
        elif self.noise_std_type == "log":
            ls = self.log_std.clamp(
                min=math.log(self.diag_std_min),
                max=math.log(self.diag_std_max),
            )
            std = torch.exp(ls).expand_as(mean)
        else:
            raise ValueError(f"Unknown noise_std_type: {self.noise_std_type}")
        self.distribution = Normal(mean, std)

    def act(self, observations: torch.Tensor, **kwargs) -> torch.Tensor:
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(self._encode(observations))

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)
