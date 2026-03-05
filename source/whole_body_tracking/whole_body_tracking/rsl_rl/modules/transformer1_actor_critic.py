from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from whole_body_tracking.rsl_rl.utils import resolve_nn_activation


# ==================== 网络组件 ====================


class PositionalEncoding(nn.Module):
    """正弦位置编码"""

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x shape (batch, seq_len, d_model)"""
        return x + self.pe[:, : x.size(1)]


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 优化：单次QKV投影
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()
        
        # 单次投影获取Q, K, V
        qkv = self.qkv_proj(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.d_k)
        q, k, v = qkv.unbind(2)
        
        # 转置
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 使用PyTorch高效注意力
        context = F.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=mask,
            dropout_p=0.0,
            is_causal=False
        )
        
        # 重塑输出
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.w_o(context)

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionwiseFeedForward, self).__init__()
        # 使用Sequential优化
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )
        
    def forward(self, x):
        return self.net(x)

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super(EncoderLayer, self).__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        # 预归一化（更稳定）
        x_norm = self.norm1(x)
        attn_output = self.self_attention(x_norm, mask)
        x = x + attn_output
        
        x_norm = self.norm2(x)
        ff_output = self.feed_forward(x_norm)
        x = x + ff_output
        
        return x


class MoELayer(nn.Module):
    """Mixture of Experts 层：根据输入（含 cmd_embed）路由到不同专家，实现风格化动作生成。

    不同 motion 风格（走、跑、跳舞等）由不同专家处理，router 根据 cmd/dynamics 表征自动选择。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int = 4,
        expert_hidden: int | None = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        expert_hidden = expert_hidden or max(output_dim * 2, 64)
        self.router = nn.Sequential(
            nn.Linear(input_dim, num_experts * 2),
            nn.ELU(),
            nn.Linear(num_experts * 2, num_experts),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, expert_hidden),
                nn.ELU(),
                nn.Linear(expert_hidden, output_dim),
            )
            for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x (batch, input_dim)  Returns: (batch, output_dim)"""
        router_logits = self.router(x)  # (batch, num_experts)
        router_weights = F.softmax(router_logits, dim=-1)  # (batch, num_experts)
        expert_outs = torch.stack([e(x) for e in self.experts], dim=1)  # (batch, num_experts, output_dim)
        out = (router_weights.unsqueeze(-1) * expert_outs).sum(dim=1)  # (batch, output_dim)
        return out

class InputMLP(nn.Module):
    """单路输入 MLP: Linear → ReLU → Linear → ReLU → Linear"""

    def __init__(self, in_dim: int, hidden_dims: list[int] = (256, 256), out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims[1], out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class Transformer1ActorCritic(nn.Module):
    """基于 Transformer 的 Actor-Critic 网络。

    观测结构（actor obs，按顺序拼接）：
        1. proprioception_history: (history_length * proprio_dim)  — 本体感受历史
        2. motion_command_window: (window_len * cmd_per_frame_dim) — 命令窗口

    网络流程：
        1. HistoryEncoder:  proprio_history → dynamics_embedding
        2. CommandEncoder:  dynamics_embedding + cmd_window → cmd_embedding
        3. Actor MLP:       [proprio_current, dynamics_embedding, cmd_embedding] → actions
        4. Critic MLP:      critic_observations → value  (直接 MLP，无编码器)
    """

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        # 观测拆分参数
        proprio_dim: int = 93,
        history_length: int = 10,
        cmd_per_frame_dim: int = 38,
        cmd_window_len: int = 21,
        # Transformer 参数
        emb_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        # MoE 参数（风格化动作追踪）
        use_moe: bool = False,
        num_experts: int = 4,
        # Actor / Critic MLP 参数
        actor_hidden_dims: list[int] = [256, 256],
        critic_hidden_dims: list[int] = [256, 256, 256],
        activation: str = "elu",
        # 噪声参数
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        if kwargs:
            print(
                "TransformerActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        activation_fn = resolve_nn_activation(activation)

        # ---- 观测拆分配置 ----
        self.proprio_dim = proprio_dim
        self.history_length = history_length
        self.cmd_per_frame_dim = cmd_per_frame_dim
        self.cmd_window_len = cmd_window_len
        # 目前没有额外的 actor obs（如额外特征），保持接口兼容预留该字段
        self.other_obs_dim = 0
        self.ffn_dim = 512
        self.proprio_history_dim = history_length * proprio_dim
        self.cmd_window_flat_dim = cmd_window_len * cmd_per_frame_dim
        expected_actor_obs = self.proprio_history_dim + self.cmd_window_flat_dim + self.other_obs_dim

        if num_actor_obs != expected_actor_obs:
            print(
                f"[Transformer1ActorCritic] WARNING: num_actor_obs={num_actor_obs} != "
                f"expected={expected_actor_obs} (proprio_history={self.proprio_history_dim} + "
                f"cmd_window={self.cmd_window_flat_dim} + other_obs={self.other_obs_dim}). Will use num_actor_obs as-is."
            )

        # ---- 编码器 ----
        self.obs_mlp = InputMLP(self.proprio_dim, (256, 256), emb_dim)
        self.command_mlp = InputMLP(self.cmd_per_frame_dim, (256, 256), emb_dim)
        self.future_command_mlp = InputMLP(self.cmd_per_frame_dim * cmd_window_len, (256, 256), emb_dim)
        self.history_mlp = InputMLP(self.proprio_dim * history_length, (256, 256), emb_dim)
        self.positional_encoding = PositionalEncoding(emb_dim, 200)
        
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(emb_dim, nhead, self.ffn_dim)
            for _ in range(num_layers)
        ])

        actor_input_dim = self.ffn_dim
        self.output_projection = nn.Linear(emb_dim, actor_input_dim)

        # ---- Actor MLP (可选 MoE 增强风格化追踪) ----
        # 输入 = 当前帧本体感受 + dynamics embedding + command embedding
        actor_layers = []
        prev_dim = actor_input_dim
        for i, hidden_dim in enumerate(actor_hidden_dims):
            if use_moe and i == 0:
                # 第一层用 MoE：根据 cmd/dynamics 路由到不同风格专家
                actor_layers.append(MoELayer(prev_dim, hidden_dim, num_experts=num_experts))
            else:
                actor_layers.append(nn.Linear(prev_dim, hidden_dim))
            actor_layers.append(activation_fn)
            prev_dim = hidden_dim
        actor_layers.append(nn.Linear(prev_dim, num_actions))
        self.actor = nn.Sequential(*actor_layers)
        self.use_moe = use_moe

        # ---- Critic MLP ----
        critic_layers = []
        prev_dim = num_critic_obs
        for hidden_dim in critic_hidden_dims:
            critic_layers.append(nn.Linear(prev_dim, hidden_dim))
            critic_layers.append(activation_fn)
            prev_dim = hidden_dim
        critic_layers.append(nn.Linear(prev_dim, 1))
        self.critic = nn.Sequential(*critic_layers)

        print(f"HistoryEncoder: obs_dim={proprio_dim}, emb_dim={emb_dim}, seq_len={history_length}, num_layers={num_layers}")
        print(f"CommandEncoder: cmd_dim={cmd_per_frame_dim}, emb_dim={emb_dim}, window_len={cmd_window_len}")
        moe_str = f" [MoE×{num_experts}]" if use_moe else ""
        print(f"Actor MLP: input_dim={actor_input_dim} → {actor_hidden_dims} → {num_actions}{moe_str}")
        print(f"Critic MLP: input_dim={num_critic_obs} → {critic_hidden_dims} → 1")

        # ---- 动作噪声 ----
        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown noise_std_type: {self.noise_std_type}")

        self.distribution: Normal | None = None
        Normal.set_default_validate_args(False)

    # ---- 观测拆分 ----

    def _split_obs(self, observations: torch.Tensor):
        """将展平的 actor 观测拆分为本体感受历史和命令窗口。

        Args:
            observations: (batch, num_actor_obs)

        Returns:
            proprio_history: (batch, history_length, proprio_dim)
            proprio_current: (batch, proprio_dim) — 历史中最新的一帧
            cmd_window: (batch, cmd_window_len, cmd_per_frame_dim)
        """
        idx = 0
        # 本体感受历史
        proprio_flat = observations[:, idx : idx + self.proprio_history_dim]
        proprio_history = proprio_flat.view(-1, self.history_length, self.proprio_dim)
        idx += self.proprio_history_dim
        
        # 当前帧本体感受 = 历史中最新的一帧（最后一帧）
        proprio_current = proprio_history[:, -1, :]

        # 命令窗口
        cmd_flat = observations[:, idx : idx + self.cmd_window_flat_dim]
        cmd_window = cmd_flat.view(-1, self.cmd_window_len, self.cmd_per_frame_dim)
        idx += self.cmd_window_flat_dim

        cmd_current = cmd_window[:, 0, :]

        return proprio_flat, proprio_current, cmd_flat, cmd_current

    def _compute_actor_input(self, observations: torch.Tensor) -> torch.Tensor:
        """编码观测 → 拼接 actor 输入。"""
        proprio_history, proprio_current, cmd_window, cmd_current = self._split_obs(observations)
        obs_emb = self.obs_mlp(proprio_current)
        cmd_emb = self.command_mlp(cmd_current)
        future_cmd_emb = self.future_command_mlp(cmd_window)
        history_emb = self.history_mlp(proprio_history)
        seq = torch.cat([obs_emb.unsqueeze(1), 
                        cmd_emb.unsqueeze(1), 
                        future_cmd_emb.unsqueeze(1), 
                        history_emb.unsqueeze(1)], dim=1)
        seq = self.positional_encoding(seq)
        for layer in self.encoder_layers:
            seq = layer(seq)
        seq = self.output_projection(seq[:, 0, :])
        return seq

    # ---- 标准接口 ----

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
        mean = self.actor(self._compute_actor_input(observations))
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown noise_std_type: {self.noise_std_type}")
        self.distribution = Normal(mean, std)

    def act(self, observations: torch.Tensor, **kwargs) -> torch.Tensor:
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(self._compute_actor_input(observations))

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)

    def load_state_dict(self, state_dict, strict=True):
        super().load_state_dict(state_dict, strict=strict)
        return True

