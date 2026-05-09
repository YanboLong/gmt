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
from vector_quantize_pytorch import FSQ
from whole_body_tracking.rsl_rl.modules.transformer_actor_critic import CNNHistoryEncoder
from whole_body_tracking.rsl_rl.utils import resolve_nn_activation


def _sonic_gated_linear(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    """h = W x + b; return h * sigmoid(h) — matches Gemm + Sigmoid + Mul in SONIC ONNX."""
    h = linear(x)
    return F.silu(h)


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
        self.num_token_num = 2
        #h1, h2, h3, h4 = 2048, 1024, 512, 512
        h1, h2, h3  = 1024, 512, 256
        self.fc1 = nn.Linear(cmd_flat_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        #self.fc4 = nn.Linear(h3, h4)
        #self.fc_out = nn.Linear(h4, token_dim)
        self.fc_out = nn.Linear(h3, token_dim)
        # FSQ 要求输入为 (b, n, d)，且 d == len(levels)；每维 token 标量用 num_levels 级量化
        # fsq_levels = [num_levels] * token_dim
        # self.quantizer = FSQ(levels=fsq_levels)
        self.quantizer = FiniteScalarQuantizeSTE(dim=token_dim, num_levels=num_levels)

    @property
    def output_token_dim(self) -> int:
        """展平后送入 policy 的 token 维数 = ``token_dim * num_token_num``。"""
        return self.token_dim

    def forward(self, cmd_window: torch.Tensor) -> torch.Tensor:
        x = cmd_window.reshape(cmd_window.shape[0], -1)
        x = _sonic_gated_linear(x, self.fc1)
        x = _sonic_gated_linear(x, self.fc2)
        x = _sonic_gated_linear(x, self.fc3)
        # x = _sonic_gated_linear(x, self.fc4)
        z = self.fc_out(x)
        token = self.quantizer(z)
        # # vector_quantize_pytorch.FSQ 需要 3D：(batch, seq, dim)；单 token 序列用 n=1
        # z = z.view(*z.shape[:-1], self.num_token_num, self.token_dim)
        # # z = z.repeat(1, self.num_token_num, 1)
        # token, _ = self.quantizer(z)
        # token = token.contiguous()
        # # 输出压回 (batch, token_dim) 供 policy 拼接
        # token = token.view(z.shape[0], -1)
        return token


class SonicControlDecoder(nn.Module):
    """控制解码器（策略体）：宽度 [2048,2048,1024,1024,512,512] + 输出层。

    输入为拼接后的观测向量（本体历史展平 + 可选 extra + FSQ token）。
    """

    def __init__(self, in_dim: int, num_actions: int) -> None:
        super().__init__()
        # h = [2048, 2048, 1024, 1024, 512, 512]
        h = [1024, 512, 512, 256]
        self.fc1 = nn.Linear(in_dim, h[0])
        self.fc2 = nn.Linear(h[0], h[1])
        self.fc3 = nn.Linear(h[1], h[2])
        self.fc4 = nn.Linear(h[2], h[3])
        # self.fc5 = nn.Linear(h[3], h[4])
        # self.fc6 = nn.Linear(h[4], h[5])
        self.fc_out = nn.Linear(h[3], num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _sonic_gated_linear(x, self.fc1)
        x = _sonic_gated_linear(x, self.fc2)
        x = _sonic_gated_linear(x, self.fc3)
        x = _sonic_gated_linear(x, self.fc4)
        # x = _sonic_gated_linear(x, self.fc5)
        # x = _sonic_gated_linear(x, self.fc6)
        return self.fc_out(x)


class SonicMotionReferenceDecoder(nn.Module):
    """机器人运动解码器 𝒟_r（SONIC Table 3「Decoder (refs)」）。

    将 universal token z 映射回机器人运动指令 ĝ_r（展平维度 ``cmd_window_flat_dim``），
    用于辅助损失 L_recon = MSE(𝒟_r(z), g_r)。隐藏层 [2048, 1024, 512, 512]，门控与 𝒟_c 一致。
    """

    def __init__(self, token_dim: int, cmd_flat_dim: int) -> None:
        super().__init__()
        # h1, h2, h3, h4 = 2048, 1024, 512, 512
        h1, h2, h3 = 1024, 512, 256
        self.fc1 = nn.Linear(token_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        # self.fc4 = nn.Linear(h3, h4)
        # self.fc_out = nn.Linear(h4, cmd_flat_dim)
        self.fc_out = nn.Linear(h3, cmd_flat_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = _sonic_gated_linear(z, self.fc1)
        x = _sonic_gated_linear(x, self.fc2)
        x = _sonic_gated_linear(x, self.fc3)
        # x = _sonic_gated_linear(x, self.fc4)
        return self.fc_out(x)


class SonicAuxiliaryDecoder(nn.Module):
    """轻量辅助解码器：从 token / history embedding 解码任务空间监督目标。"""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        # h1, h2, h3, h4 = 2048, 1024, 512, 512
        h1, h2, h3 = 1024, 512, 256
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, h3)
        # self.fc4 = nn.Linear(h3, h4)
        # self.fc_out = nn.Linear(h4, out_dim)
        self.fc_out = nn.Linear(h3, out_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = _sonic_gated_linear(z, self.fc1)
        x = _sonic_gated_linear(x, self.fc2)
        x = _sonic_gated_linear(x, self.fc3)
        # x = _sonic_gated_linear(x, self.fc4)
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
        # ---- 本体历史编码器 ----
        history_encoder_type: str = "flatten",
        history_emb_dim: int = 256,
        history_cnn_kernel_size: list[int] | None = None,
        history_cnn_filter_size: list[int] | None = None,
        history_cnn_stride_size: list[int] | None = None,
        **kwargs,
    ) -> None:
        if kwargs:
            print(
                "SonicRobotMotionActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        
        critic_hidden_dims = critic_hidden_dims or [256, 256, 256]

        self.proprio_dim = proprio_dim
        self.history_length = history_length
        self.cmd_per_frame_dim = cmd_per_frame_dim
        self.cmd_window_len = cmd_window_len
        self.token_dim = token_dim
        self.num_critic_obs = num_critic_obs
        self.enable_motion_reconstruction = enable_motion_reconstruction
        self.diag_std_min = float(diag_std_min)
        self.diag_std_max = float(diag_std_max)

        self.proprio_history_dim = history_length * proprio_dim
        self.cmd_window_flat_dim = cmd_window_len * cmd_per_frame_dim
        expected_actor_obs = self.proprio_history_dim + self.cmd_window_flat_dim
        # 多出的维度按 TransformerActorCritic 的约定当作 ``other_obs`` 追加到 actor 输入尾部，
        # 避免之前只打印警告却静默丢弃导致的隐性 bug
        self.other_obs_dim = max(0, num_actor_obs - expected_actor_obs)
        if num_actor_obs != expected_actor_obs:
            print(
                f"[SonicRobotMotionActorCritic] WARNING: num_actor_obs={num_actor_obs} != "
                f"expected={expected_actor_obs} (proprio_history={self.proprio_history_dim} + "
                f"cmd_window={self.cmd_window_flat_dim}). Using other_obs_dim={self.other_obs_dim}."
            )

        self.robot_encoder = SonicRobotMotionEncoder(
            cmd_flat_dim=self.cmd_window_flat_dim,
            token_dim=token_dim,
            num_levels=fsq_num_levels,
        )
        self.token_out_dim = self.robot_encoder.output_token_dim

        # ---- 本体历史编码器 ----
        # "flatten"：保留原逻辑（历史展平直接喂 MLP）；
        # "cnn"：用 ``CNNHistoryEncoder`` 沿时间轴做 1D 卷积压缩为 ``history_emb_dim``，
        #        并在 actor 输入里显式拼一份 ``proprio_current``（最新帧），缓解当前帧
        #        被长历史淹没、MLP 对时序顺序无感的问题。
        history_encoder_type = history_encoder_type.lower()
        if history_encoder_type == "flatten":
            self.history_encoder = None
            self.history_out_dim = self.proprio_history_dim
            self.include_proprio_current = False
        elif history_encoder_type == "cnn":
            self.history_encoder = CNNHistoryEncoder(
                obs_dim=proprio_dim,
                emb_dim=history_emb_dim,
                seq_len=history_length,
                kernel_size=history_cnn_kernel_size,
                filter_size=history_cnn_filter_size,
                stride_size=history_cnn_stride_size,
            )
            self.history_out_dim = history_emb_dim
            self.include_proprio_current = True
        else:
            raise ValueError(
                f"Unknown history_encoder_type: {history_encoder_type}. Choices: 'flatten', 'cnn'."
            )
        self.history_encoder_type = history_encoder_type

        current_frame_dim = proprio_dim if self.include_proprio_current else 0
        policy_in_dim = (
            current_frame_dim + self.history_out_dim + self.token_out_dim + self.other_obs_dim
        )
        self.actor = SonicControlDecoder(policy_in_dim, num_actions)

        self.motion_ref_decoder: SonicMotionReferenceDecoder | None
        if enable_motion_reconstruction:
            self.motion_ref_decoder = SonicMotionReferenceDecoder(
                token_dim=self.token_out_dim,
                cmd_flat_dim=self.cmd_window_flat_dim,
            )
        else:
            self.motion_ref_decoder = None
        # critic observation 当前约定：
        # [critic_command_obs | proprioception_obs | base_lin_vel_history | robot_body_pos | motion_body_pos]
        # 其中 critic_command_obs 比 actor command 每帧多 anchor_pos_b(3)。
        self.critic_command_flat_dim = self.cmd_window_len * (self.cmd_per_frame_dim + 3)
        self.critic_body_pos_prefix_dim = self.critic_command_flat_dim + self.proprio_history_dim + 3 * self.history_length
        body_pos_tail_dim = self.num_critic_obs - self.critic_body_pos_prefix_dim
        if body_pos_tail_dim > 0 and body_pos_tail_dim % 2 == 0:
            self.body_pos_dim = body_pos_tail_dim // 2
            self.motion_body_pos_decoder: SonicAuxiliaryDecoder | None = SonicAuxiliaryDecoder(
                in_dim=self.token_out_dim,
                out_dim=self.body_pos_dim,
            )
            self.robot_body_pos_decoder: SonicAuxiliaryDecoder | None = SonicAuxiliaryDecoder(
                in_dim=self.history_out_dim,
                out_dim=self.body_pos_dim,
            )
        else:
            self.body_pos_dim = 0
            self.motion_body_pos_decoder = None
            self.robot_body_pos_decoder = None
            print(
                "[SonicRobotMotionActorCritic] WARNING: cannot infer body_pos_dim from critic obs. "
                f"num_critic_obs={num_critic_obs}, expected_prefix={self.critic_body_pos_prefix_dim}."
            )

        critic_layers: list[nn.Module] = []
        prev_dim = num_critic_obs
        for hidden_dim in critic_hidden_dims:
            critic_layers.append(nn.Linear(prev_dim, hidden_dim))
            critic_layers.append(torch.nn.SiLU())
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
        body_pos_aux_params = (
            sum(p.numel() for p in self.motion_body_pos_decoder.parameters())
            + sum(p.numel() for p in self.robot_body_pos_decoder.parameters())
            if self.motion_body_pos_decoder is not None and self.robot_body_pos_decoder is not None
            else 0
        )

        hist_params = (
            sum(p.numel() for p in self.history_encoder.parameters()) if self.history_encoder is not None else 0
        )

        print("=" * 60)
        print("SonicRobotMotionActorCritic (robot-motion path only, Table 3 widths)")
        print("=" * 60)
        if self.history_encoder is None:
            print(
                f"  History: flatten  proprio={proprio_dim}×T={history_length}={self.proprio_history_dim}"
            )
        else:
            print(
                f"  History: cnn      proprio={proprio_dim}×T={history_length} → emb={self.history_out_dim}"
                f"  (+current_frame={proprio_dim})"
            )
        print(
            f"  Robot encoder: cmd_flat={self.cmd_window_flat_dim} → FSQ "
            f"token_dim={token_dim}×{self.robot_encoder.num_token_num}={self.token_out_dim}, L={fsq_num_levels}"
        )
        if self.motion_ref_decoder is not None:
            print(
                f"  Motion ref decoder D_r: token_in={self.token_out_dim} → cmd_flat={self.cmd_window_flat_dim} [2048,1024,512,512]"
            )
        print(
            f"  Body pos aux decoders: token/history → body_pos={self.body_pos_dim} [512,256]"
        )
        print(
            f"  Policy MLP in_dim={policy_in_dim} → {num_actions}"
            f"  (other_obs_dim={self.other_obs_dim})"
        )
        print(f"  Critic: {num_critic_obs} → {critic_hidden_dims} → 1")
        print("-" * 60)
        print(
            f"  Params — history_enc: {hist_params:,}  robot_enc: {enc_params:,}  "
            f"motion_dec: {dec_r_params:,}  body_pos_aux: {body_pos_aux_params:,}  "
            f"actor: {act_params:,}  critic: {cri_params:,}  "
            f"total: {total_params:,}"
        )
        print("=" * 60)

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown noise_std_type: {noise_std_type}")

        print("std_clamp_min:", diag_std_min)
        print("std_clamp_max:", diag_std_max)
        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)
        # 由 ``update_distribution`` 写入，供 ``motion_reconstruction_loss(..., motion_token=...)`` 复用，避免同 batch 二次过 encoder
        self._last_motion_token: torch.Tensor | None = None
        self._last_history_feature: torch.Tensor | None = None

    def _split_obs(self, observations: torch.Tensor):
        """拆分为 (proprio_flat, cmd_flat, other_obs)。

        与 TransformerActorCritic 对齐：``proprio_flat`` 仍保持展平布局以便下游复用；
        ``other_obs`` 承接超过 ``expected_actor_obs`` 的尾部维度，避免静默丢失。
        """
        idx = 0
        proprio_flat = observations[:, idx : idx + self.proprio_history_dim]
        idx += self.proprio_history_dim
        cmd_flat = observations[:, idx : idx + self.cmd_window_flat_dim]
        idx += self.cmd_window_flat_dim
        if self.other_obs_dim > 0:
            other_obs = observations[:, idx : idx + self.other_obs_dim]
        else:
            other_obs = None
        return proprio_flat, cmd_flat, other_obs

    def encode_robot_motion_token(self, cmd_window: torch.Tensor) -> torch.Tensor:
        """z = FSQ(E_r(g_r))，供自定义 loss（如 L_token / L_cycle）使用。"""
        return self.robot_encoder(cmd_window)

    def decode_robot_motion_command(self, z: torch.Tensor) -> torch.Tensor:
        """ĝ_r = 𝒟_r(z)，形状 ``(B, cmd_window_flat_dim)``。"""
        if self.motion_ref_decoder is None:
            raise RuntimeError("motion_ref_decoder disabled (enable_motion_reconstruction=False)")
        return self.motion_ref_decoder(z)

    def motion_reconstruction_loss(
        self, observations: torch.Tensor, motion_token: torch.Tensor | None = None
    ) -> torch.Tensor:
        """L_recon 的单路项：mean(‖𝒟_r(z_r) − g_r‖²)（batch 上 MSE）。

        若传入 ``motion_token``（与 ``update_distribution`` / ``_encode_with_token`` 中 ``robot_encoder`` 输出相同），
        则不再重复前向 encoder，显存与算力更省；须与 ``observations`` 同 batch 维且来自同一条命令窗（数值上一致即可）。
        """
        if self.motion_ref_decoder is None:
            return observations.new_zeros(())
        _, cmd_flat, _ = self._split_obs(observations)
        cmd_flat = cmd_flat.reshape(cmd_flat.shape[0], -1)
        z = motion_token if motion_token is not None else self.robot_encoder(cmd_flat)
        pred = self.motion_ref_decoder(z)
        return F.mse_loss(pred, cmd_flat)

    def _split_body_pos_targets(self, critic_observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.body_pos_dim <= 0:
            raise RuntimeError("body_pos_dim is not available; check critic observation layout.")
        robot_body_pos = critic_observations[
            :, self.critic_body_pos_prefix_dim : self.critic_body_pos_prefix_dim + self.body_pos_dim
        ]
        motion_body_pos = critic_observations[
            :, self.critic_body_pos_prefix_dim + self.body_pos_dim : self.critic_body_pos_prefix_dim + 2 * self.body_pos_dim
        ]
        return robot_body_pos, motion_body_pos

    def body_pos_auxiliary_loss(
        self,
        observations: torch.Tensor,
        critic_observations: torch.Tensor,
        motion_token: torch.Tensor | None = None,
        history_feature: torch.Tensor | None = None,
        next_critic_observations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """任务空间辅助监督：

        - motion token 解码 ``motion_body_pos``，让未来参考 token 更关注关键跟踪点位置。
        - history encoder 解码 ``robot_body_pos``，让本体历史特征携带当前机器人任务空间状态。

        若传入 ``next_critic_observations``，则目标为下一帧的 body_pos（预测任务）；
        否则目标为当前帧的 body_pos（重构任务）。
        """
        if self.motion_body_pos_decoder is None or self.robot_body_pos_decoder is None:
            return observations.new_zeros(())

        proprio_flat, cmd_flat, _ = self._split_obs(observations)
        z = motion_token if motion_token is not None else self.robot_encoder(cmd_flat)
        if history_feature is None:
            history_feature = self._encode_history_feature(proprio_flat)

        # Use next frame target if provided (prediction), otherwise current frame (reconstruction)
        target_source = next_critic_observations if next_critic_observations is not None else critic_observations
        target_robot_body_pos, target_motion_body_pos = self._split_body_pos_targets(target_source)
        pred_motion_body_pos = self.motion_body_pos_decoder(z)
        pred_robot_body_pos = self.robot_body_pos_decoder(history_feature)
        return F.mse_loss(pred_motion_body_pos, target_motion_body_pos) + F.mse_loss(
            pred_robot_body_pos, target_robot_body_pos
        )

    def _encode_history_feature(self, proprio_flat: torch.Tensor) -> torch.Tensor:
        if self.history_encoder is None:
            return proprio_flat
        proprio_history = proprio_flat.view(-1, self.history_length, self.proprio_dim)
        return self.history_encoder(proprio_history)

    def _encode_with_token(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        proprio_flat, cmd_flat, other_obs = self._split_obs(observations)
        token = self.robot_encoder(cmd_flat)

        parts: list[torch.Tensor] = []
        if self.history_encoder is None:
            # flatten 模式：保持原行为，本体历史作为长向量直接接入 MLP
            history_feat = proprio_flat
            parts.append(proprio_flat)
        else:
            # CNN 模式：reshape 成 (B, T, D) 后沿时间做 1D 卷积压缩到 ``history_emb_dim``；
            # 同时显式拼一份最新帧（``CircularBuffer`` 保证 ``[:, -1, :]`` 为当前帧）作为 skip 路径，
            # 让 policy 不必从压缩 embedding 里再还原当前状态
            proprio_history = proprio_flat.view(-1, self.history_length, self.proprio_dim)
            history_feat = self.history_encoder(proprio_history)
            if self.include_proprio_current:
                parts.append(proprio_history[:, -1, :])
            parts.append(history_feat)
        self._last_history_feature = history_feat
        parts.append(token)
        if other_obs is not None:
            parts.append(other_obs)
        actor_input = torch.cat(parts, dim=-1)
        return actor_input, token

    def _encode(self, observations: torch.Tensor) -> torch.Tensor:
        actor_input, _ = self._encode_with_token(observations)
        return actor_input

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

    def set_std(self):
        if self.noise_std_type == "scalar":
            with torch.no_grad():
                if torch.any(torch.isnan(self.std)) or torch.any(torch.isinf(self.std)):
                    self.std.data = torch.nan_to_num(
                        self.std.data,
                        nan=0.05,
                        posinf=self.diag_std_max,
                        neginf=self.diag_std_min,
                    )
                self.std.clamp_(min=self.diag_std_min, max=self.diag_std_max)
            return self.std
        elif self.noise_std_type == "log":
            # First, handle NaN or inf in log_std
            if torch.any(torch.isnan(self.log_std)) or torch.any(torch.isinf(self.log_std)):
                print("[ERROR] log_std contains NaN or Inf! Resetting to safe values.")
                with torch.no_grad():
                    self.log_std.data = torch.log(torch.ones_like(self.log_std) * 0.5)
            log_std_clamped = torch.clamp(
                self.log_std,
                min=torch.log(
                    torch.tensor(self.diag_std_min, dtype=self.log_std.dtype, device=self.log_std.device)
                ),
                max=torch.log(
                    torch.tensor(self.diag_std_max, dtype=self.log_std.dtype, device=self.log_std.device)
                ),
            )
            std = torch.exp(log_std_clamped)
            std = torch.clamp(std, min=self.diag_std_min, max=self.diag_std_max)
            return std
        else:
            raise ValueError(f"Unknown noise_std_type: {self.noise_std_type}")

    def update_distribution(self, observations: torch.Tensor):
        actor_input, token = self._encode_with_token(observations)
        self._last_motion_token = token
        mean = self.actor(actor_input)
        # 对角 std 为无界 Parameter 时，Adam 可能在 step 与 clamp 之间把 std 更新为负/NaN；
        # Normal.sample 要求 std>=0，此处前向必须钳在合法区间（与 SONIC Table 4 一致时可设 1e-3~0.5）。
        std = self.set_std()
        # clamp 无法去掉 NaN；与 PPO 侧 nan_to_num 对齐，并尊重 diag_std 区间
        if torch.any(torch.isnan(std)) or torch.any(torch.isinf(std)) or torch.any(std <= 0):
            std = torch.nan_to_num(
                std,
                nan=self.diag_std_min,
                posinf=self.diag_std_max,
                neginf=self.diag_std_min,
            )
            std = std.clamp(min=self.diag_std_min, max=self.diag_std_max)
        self.distribution = Normal(mean, std.clamp(min=self.diag_std_min))

    def act(self, observations: torch.Tensor, **kwargs) -> torch.Tensor:
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(self._encode(observations))

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)
