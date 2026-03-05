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


class CausalSelfAttention(nn.Module):
    """因果自注意力层 (Pre-LN)
    
    论文公式 (10):
        H⁽¹⁾ = H⁽⁰⁾ + MHA(LN(H⁽⁰⁾))
    """

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        # self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=0.0, batch_first=True)
        self.multihead_attn = MultiHeadAttention(d_model, nhead)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: x shape (batch, seq_len, d_model)"""
        seq_len = x.size(1)
        # 因果掩码：上三角为 -inf
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device) * float("-inf"), diagonal=1)
        # Pre-LN: H⁽¹⁾ = H⁽⁰⁾ + MHA(LN(H⁽⁰⁾))
        x_norm = self.layer_norm(x)
        # attn_output, _ = self.multihead_attn(x_norm, x_norm, x_norm, attn_mask=mask, need_weights=False)
        attn_output = self.multihead_attn(x_norm, mask)
        x = x + attn_output
        return x


class CausalTransformerBlock(nn.Module):
    """单层 Pre-LN 因果 Transformer Block: CausalSelfAttention + FFN"""

    def __init__(self, d_model: int, nhead: int, ffn_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.causal_attn = CausalSelfAttention(d_model, nhead, dropout)
        self.ffn_ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.ELU(),
            nn.Linear(ffn_mult * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.causal_attn(x)
        x = x + self.ffn(self.ffn_ln(x))
        return x


class HistoryEncoder(nn.Module):
    """历史本体感受编码器 (Pre-LN Transformer)
    
    论文公式 (8)-(11):
        E = MLP(o)                              — (8) MLP嵌入
        Ẽ = E + P                               — (9) 位置编码
        H⁽¹⁾ = H⁽⁰⁾ + MHA(LN(H⁽⁰⁾))           — (10) 因果自注意力 + 残差
        H⁽²⁾ = H⁽¹⁾ + MLP(LN(H⁽¹⁾))           — (10) FFN + 残差
        H̄ = LN(H⁽²⁾)                          — (10) 最终LN
        h_t[j] = max_τ H̄_τ[j]                 — (11) last token / 最大池化
    """

    def __init__(
        self,
        obs_dim: int,
        emb_dim: int = 128,
        seq_len: int = 10,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.obs_dim = obs_dim
        self.emb_dim = emb_dim
        self.num_layers = num_layers

        # (8) MLP 嵌入层
        self.mlp = nn.Sequential(
            nn.Linear(obs_dim, 2 * emb_dim),
            nn.ELU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        # (9) 位置编码
        self.pos_encoder = PositionalEncoding(emb_dim, max_len=seq_len)
        # (10) 堆叠 num_layers 个因果 Transformer Block
        self.layers = nn.ModuleList([
            CausalTransformerBlock(emb_dim, nhead, ffn_mult=2, dropout=dropout)
            for _ in range(num_layers)
        ])
        # (10) 最终LN: H̄ = LN(H⁽²⁾)
        self.final_ln = nn.LayerNorm(emb_dim)

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_history: (batch, seq_len, obs_dim)
        Returns:
            dynamics_embedding: (batch, emb_dim)
        """
        # (8) MLP 嵌入
        tokens = self.mlp(obs_history)  # (batch, seq_len, emb_dim)
        # (9) 位置编码
        tokens = self.pos_encoder(tokens)
        # (10) 堆叠 Transformer Block
        for layer in self.layers:
            tokens = layer(tokens)
        # (10) H̄ = LN(H⁽²⁾)
        tokens = self.final_ln(tokens)
        # (11) last token（因果模型标准做法）
        dynamics_embedding = tokens[:, -1, :]
        return dynamics_embedding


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


class CommandEncoder(nn.Module):
    """命令编码器 (Pre-LN, dynamics-conditioned cross-attention)
    
    论文公式 (13)-(15):
        q_t = MLP_dyn(h_t)                                — (13) 动态query
        Z̃ = MLP_cmd(g) + P_cmd                            — (14) 命令token
        s⁽¹⁾ = q_t + MHA(LN(q_t), Z̃)                     — (15) 交叉注意力 + 残差
        s⁽²⁾ = s⁽¹⁾ + MLP(LN(s⁽¹⁾))                      — (15) FFN + 残差
        u_t = LN(s⁽²⁾)                                    — (15) 最终LN
    """

    def __init__(
        self,
        cmd_dim: int,
        emb_dim: int = 128,
        window_len: int = 21,
        nhead: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window_len = window_len
        self.emb_dim = emb_dim

        # (14) 命令 MLP
        self.cmd_mlp = nn.Sequential(
            nn.Linear(cmd_dim, emb_dim),
            nn.ELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # (14) 位置编码
        self.pos_encoder = PositionalEncoding(emb_dim, max_len=window_len)
        # (13) 动态 MLP（将 dynamics embedding 映射为 query）
        self.dyn_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # (15) 交叉注意力: s⁽¹⁾ = q + MHA(LN(q), Z̃)
        self.cross_attn_ln = nn.LayerNorm(emb_dim)
        self.cross_attn = nn.MultiheadAttention(emb_dim, nhead, dropout=0.0, batch_first=True)
        # (15) FFN: s⁽²⁾ = s⁽¹⁾ + MLP(LN(s⁽¹⁾))
        self.ffn_ln = nn.LayerNorm(emb_dim)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        # (15) 最终LN: u = LN(s⁽²⁾)
        self.final_ln = nn.LayerNorm(emb_dim)

    def forward(self, dynamics_embed: torch.Tensor, cmd_window: torch.Tensor) -> torch.Tensor:
        """
        Args:
            dynamics_embed: (batch, emb_dim) — 来自 HistoryEncoder
            cmd_window: (batch, window_len, cmd_dim)
        Returns:
            cmd_embed: (batch, emb_dim)
        """
        # (14) 命令嵌入 + 位置编码: Z̃ = MLP_cmd(g) + P_cmd
        cmd_tokens = self.cmd_mlp(cmd_window)  # (batch, window_len, emb_dim)
        cmd_tokens = self.pos_encoder(cmd_tokens)
        # 提取当前帧的命令（添加位置编码后，索引5对应当前帧）
        current_cmd_token = cmd_tokens[:, 0:1]  # (batch, 1, emb_dim)
        
        # (13) 动态查询向量: q_t = MLP_dyn(h_t)
        # 方案1：使用 MLP 变换（当前实现，可以学习更好的 query 表示）
        query = self.dyn_mlp(dynamics_embed).unsqueeze(1)  # (batch, 1, emb_dim)
        # 方案2：直接使用 dynamics_embed（简化版，如果不需要特征变换）
        # query = dynamics_embed.unsqueeze(1)  # (batch, 1, emb_dim)
        
        # (15) s⁽¹⁾ = q_t + MHA(LN(q_t), Z̃)
        # 注意：虽然 dynamics_embed 之前有 LayerNorm，但经过最大池化和 dyn_mlp 后分布已改变
        # Pre-LN 架构要求在每个子层（attention/FFN）之前都做 LayerNorm，确保输入分布稳定
        query_norm = self.cross_attn_ln(query)
        attn_output, _ = self.cross_attn(query_norm, cmd_tokens, cmd_tokens)
        
        # 残差连接：结合 query（动态信息）和当前帧命令（直接信息）
        # 方案1：直接使用当前帧作为残差（强调当前帧的重要性）
        s = current_cmd_token + attn_output
        # 方案2：加权组合（平衡 query 和当前帧，可选）
        # alpha = 0.3  # query 权重，可调
        # s = alpha * query + (1 - alpha) * current_cmd_token + attn_output
        # (15) s⁽²⁾ = s⁽¹⁾ + MLP(LN(s⁽¹⁾))
        s = s + self.ffn(self.ffn_ln(s))
        
        # (15) u_t = LN(s⁽²⁾)
        cmd_embed = self.final_ln(s).squeeze(1)  # (batch, emb_dim)
        
        return cmd_embed


# ==================== Actor-Critic 主模块 ====================


class TransformerActorCritic(nn.Module):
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

        self.proprio_history_dim = history_length * proprio_dim
        self.cmd_window_flat_dim = cmd_window_len * cmd_per_frame_dim
        expected_actor_obs = self.proprio_history_dim + self.cmd_window_flat_dim
        self.other_obs_dim = 0 
        if num_actor_obs != expected_actor_obs:
            print(
                f"[TransformerActorCritic] WARNING: num_actor_obs={num_actor_obs} != "
                f"expected={expected_actor_obs} (proprio_history={self.proprio_history_dim} + "
                f"cmd_window={self.cmd_window_flat_dim} + other_obs={self.other_obs_dim}). Will use num_actor_obs as-is."
            )
            self.other_obs_dim = num_actor_obs - expected_actor_obs

        # ---- 编码器 ----
        self.history_encoder = HistoryEncoder(
            obs_dim=proprio_dim,
            emb_dim=emb_dim,
            seq_len=history_length,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.command_encoder = CommandEncoder(
            cmd_dim=cmd_per_frame_dim,
            emb_dim=emb_dim,
            window_len=cmd_window_len,
            nhead=nhead,
            dropout=dropout,
        )

        # ---- Actor MLP (可选 MoE 增强风格化追踪) ----
        # 输入 = 当前帧本体感受 + dynamics embedding + command embedding
        actor_input_dim = self.other_obs_dim + proprio_dim + emb_dim + emb_dim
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

        # other obs
        if self.other_obs_dim > 0:
            other_obs = observations[:, idx :]
            proprio_current = torch.cat([proprio_current, other_obs], dim=-1)

        return proprio_history, proprio_current, cmd_window

    # ---- 前向推理 ----

    def _compute_actor_input(self, observations: torch.Tensor) -> torch.Tensor:
        """编码观测 → 拼接 actor 输入。"""
        proprio_history, proprio_current, cmd_window = self._split_obs(observations)
        # 1. 历史编码
        dynamics_embed = self.history_encoder(proprio_history)  # (batch, emb_dim)
        # 2. 命令编码
        cmd_embed = self.command_encoder(dynamics_embed, cmd_window)  # (batch, emb_dim)
        # 3. 拼接
        actor_input = torch.cat([proprio_current, dynamics_embed, cmd_embed], dim=-1)
        return actor_input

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

