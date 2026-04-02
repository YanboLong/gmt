from __future__ import annotations

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from whole_body_tracking.rsl_rl.utils import resolve_nn_activation


# ==================== 网络组件 ====================


def _conv1d_length_out(
    length_in: int,
    kernel_size: int,
    stride: int,
    padding: int = 0,
    dilation: int = 1,
) -> int:
    """与 ``nn.Conv1d`` 输出序列长度一致（默认 padding=0, dilation=1）。"""
    return (length_in + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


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

class CNNHistoryEncoder(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        emb_dim: int = 128,
        seq_len: int = 10,
        # 须满足每层 L_out>0 且下一层 kernel_size<=L_out。原 (6,3)+(4,2) 在 seq_len=10 时第一层后 L=2，第二层 k=4 非法。
        kernel_size: list[int] | None = None,
        filter_size: list[int] | None = None,
        stride_size: list[int] | None = None,
        use_batch_norm=False,  # 是否在 CNN 中使用 BatchNorm
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.emb_dim = emb_dim
        self.seq_len = seq_len
        kernel_size = kernel_size if kernel_size is not None else [4, 3]
        filter_size = filter_size if filter_size is not None else [32, 16]
        stride_size = stride_size if stride_size is not None else [2, 1]
        self.kernel_size = kernel_size
        self.filter_size = filter_size
        self.stride_size = stride_size
        self.use_batch_norm = use_batch_norm
        #define long_history CNN
        long_history_layers = []
        #define long_history 2D CNN for robot multimodal sensor data
        
        in_channels = self.obs_dim
        cnn_output_len = self.seq_len
        for out_channels, k_size, s_size in zip(filter_size, kernel_size, stride_size):
            if k_size > cnn_output_len:
                raise ValueError(
                    f"CNNHistoryEncoder: Conv1d 输入长度 {cnn_output_len} < kernel_size {k_size}。"
                    f" seq_len={self.seq_len}, kernels={kernel_size}, strides={stride_size}。"
                    f" 请减小 kernel、增大 stride 间隔、或增加历史长度。"
                )
            long_history_layers.append(
                nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=k_size, stride=s_size)
            )
            if use_batch_norm:
                long_history_layers.append(nn.BatchNorm1d(out_channels))
            long_history_layers.append(nn.ReLU())
            cnn_output_len = _conv1d_length_out(cnn_output_len, k_size, s_size)
            if cnn_output_len <= 0:
                raise ValueError(
                    f"CNNHistoryEncoder: 卷积后序列长度变为 {cnn_output_len}（非正）。"
                    f" seq_len={self.seq_len}, kernels={kernel_size}, strides={stride_size}。"
                )
            in_channels = out_channels
        cnn_output_dim = cnn_output_len * out_channels

        long_history_layers.append(nn.Flatten())
        long_history_layers.append(nn.Linear(cnn_output_dim, self.emb_dim))
        self.long_history = nn.Sequential(*long_history_layers)

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_history: (batch, seq_len, obs_dim)
        Returns:
            dynamics_embedding: (batch, emb_dim)
        """
        x = obs_history.transpose(1, 2) # 转置后形状变为 (batch_size, obs_dim, seq_len)
        tokens = self.long_history(x)
        return tokens

class MoELayer(nn.Module):
    """Mixture of Experts 层：根据输入路由到不同专家，实现风格化动作生成。

    优化点:
      1. 支持独立 router 输入（如仅用 cmd_embed 做风格路由）
      2. Top-K 稀疏路由 — 每个样本只激活 top_k 个 expert，降低计算量
      3. 负载均衡 loss — 防止 router 坍缩到少数 expert
      4. 批量并行计算 expert（einsum 代替 for 循环）
      5. 可选共享基底 + expert 残差，加速收敛
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int = 4,
        expert_hidden: int | None = None,
        top_k: int = 2,
        router_input_dim: int | None = None,
        use_shared_base: bool = True,
        balance_coef: float = 0.01,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.balance_coef = balance_coef
        self.use_shared_base = use_shared_base
        expert_hidden = expert_hidden or max(output_dim * 2, 64)

        # Router: 支持独立输入维度（如只用 cmd_embed 路由）
        r_in = router_input_dim if router_input_dim is not None else input_dim
        self.router = nn.Sequential(
            nn.Linear(r_in, num_experts * 2),
            nn.ELU(),
            nn.Linear(num_experts * 2, num_experts),
        )
        self.router_input_dim = r_in

        # 批量并行 expert: 用单个大矩阵代替 ModuleList
        # 第一层: Kaiming uniform（与 nn.Linear 默认一致）
        bound1 = 1.0 / math.sqrt(input_dim)
        self.expert_w1 = nn.Parameter(torch.empty(num_experts, input_dim, expert_hidden).uniform_(-bound1, bound1))
        self.expert_b1 = nn.Parameter(torch.empty(num_experts, expert_hidden).uniform_(-bound1, bound1))
        # 第二层: zero-init — expert 初始贡献为零，训练中逐渐学到风格残差
        self.expert_w2 = nn.Parameter(torch.zeros(num_experts, expert_hidden, output_dim))
        self.expert_b2 = nn.Parameter(torch.zeros(num_experts, output_dim))

        # 共享基底: 训练初期独自负责输出，expert 逐渐接管风格差异
        if use_shared_base:
            self.shared_base = nn.Sequential(
                nn.Linear(input_dim, expert_hidden),
                nn.ELU(),
                nn.Linear(expert_hidden, output_dim),
            )

        self._aux_loss: torch.Tensor | None = None

    def _compute_all_experts(self, x: torch.Tensor) -> torch.Tensor:
        """用 einsum 并行计算所有 expert，显存高效。[B, E, out_dim]"""
        h = torch.einsum("bi,eih->beh", x, self.expert_w1) + self.expert_b1
        h = F.elu(h)
        return torch.einsum("beh,eho->beo", h, self.expert_w2) + self.expert_b2

    def _load_balance_loss(self, router_logits: torch.Tensor, top_k_indices: torch.Tensor) -> torch.Tensor:
        """负载均衡 loss，鼓励 expert 被均匀使用。"""
        one_hot = F.one_hot(top_k_indices, self.num_experts).float()  # [B, top_k, E]
        f = one_hot.sum(dim=1).mean(dim=0)  # [E]
        p = F.softmax(router_logits, dim=-1).mean(dim=0)  # [E]
        return (f * p).sum() * self.num_experts

    def forward(self, x: torch.Tensor, router_input: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) — expert 的输入
            router_input: (batch, router_input_dim) — 可选的独立 router 输入
        Returns:
            out: (batch, output_dim)
        """
        r_in = router_input if router_input is not None else x
        router_logits = self.router(r_in)  # [B, E]

        top_k_logits, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)  # [B, top_k]
        top_k_weights = F.softmax(top_k_logits, dim=-1)  # [B, top_k]

        if self.training:
            self._aux_loss = self._load_balance_loss(router_logits, top_k_indices) * self.balance_coef

        # einsum 并行算全部 expert（E=4 时显存很小，比按样本索引权重高效得多）
        all_expert_outs = self._compute_all_experts(x)  # [B, E, out_dim]

        # 只取 top-k expert 的输出做加权（未选中的 expert 不参与梯度）
        idx_exp = top_k_indices.unsqueeze(-1).expand(-1, -1, all_expert_outs.shape[-1])
        selected_outs = torch.gather(all_expert_outs, 1, idx_exp)  # [B, top_k, out_dim]
        out = (top_k_weights.unsqueeze(-1) * selected_outs).sum(dim=1)  # [B, out_dim]

        if self.use_shared_base:
            out = self.shared_base(x) + out

        return out

    @property
    def aux_loss(self) -> torch.Tensor:
        """负载均衡辅助 loss，应加到总 loss 中。"""
        if self._aux_loss is None:
            return torch.tensor(0.0)
        return self._aux_loss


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
        # s = query + attn_output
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

    可选 ``use_actor_residual``：从 ``pretrained_checkpoint_path`` 加载权重后冻结编码器与原 actor，
    动作均值 = ``no_grad`` 下的预训练 actor 输出 + ``residual_mlp(actor_input)``；与 PPO 一起训练 critic、
    残差 MLP 与动作噪声 std。若随后 ``runner.load`` 断点续训，会在上述初始化之后再次覆盖权重，
    ``requires_grad`` 仍保持冻结设置。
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
        # 预训练 + 残差 actor：冻结编码器与原 actor，训练 critic 与 residual_mlp
        use_actor_residual: bool = False,
        pretrained_checkpoint_path: str = "",
        residual_mlp_hidden_dims: list[int] | None = None,
        pretrained_load_strict: bool = False,
        zero_init_residual_last: bool = True,
        **kwargs,
    ):
        if kwargs:
            print(
                "TransformerActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        activation_fn = resolve_nn_activation(activation)
        residual_mlp_hidden_dims = residual_mlp_hidden_dims or [256, 256]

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

        # self.history_encoder = CNNHistoryEncoder(
        #     obs_dim=proprio_dim,
        #     emb_dim=emb_dim,
        #     seq_len=history_length
        # )

        self.command_encoder = CommandEncoder(
            cmd_dim=cmd_per_frame_dim,
            emb_dim=emb_dim,
            window_len=cmd_window_len,
            nhead=nhead,
            dropout=dropout,
        )

        # ---- Actor: MoE / MLP ----
        actor_input_dim = self.other_obs_dim + proprio_dim + emb_dim + emb_dim
        self.use_moe = use_moe
        self._router_input_dim = emb_dim

        if use_moe:
            moe_output_dim = actor_hidden_dims[0]
            self.moe_layer = MoELayer(
                actor_input_dim, moe_output_dim,
                num_experts=num_experts,
                router_input_dim=self._router_input_dim,
            )
            self.actor_head = nn.Sequential(
                activation_fn,
                nn.Linear(moe_output_dim, num_actions),
            )
            print(f"Actor MoE: input={actor_input_dim}, router_input={self._router_input_dim}, "
                  f"experts={num_experts}, top_k={self.moe_layer.top_k} → "
                  f"{moe_output_dim} → {num_actions}")
        else:
            actor_layers: list[nn.Module] = []
            prev_dim = actor_input_dim
            for hidden_dim in actor_hidden_dims:
                actor_layers.append(nn.Linear(prev_dim, hidden_dim))
                actor_layers.append(activation_fn)
                prev_dim = hidden_dim
            actor_layers.append(nn.Linear(prev_dim, num_actions))
            self.actor = nn.Sequential(*actor_layers)
            print(f"Actor MLP: input_dim={actor_input_dim} → {actor_hidden_dims} → {num_actions}")

        self.use_actor_residual = use_actor_residual
        self._actor_backbone_frozen = False
        if use_actor_residual:
            r_layers: list[nn.Module] = []
            r_dim = actor_input_dim
            for h in residual_mlp_hidden_dims:
                r_layers.append(nn.Linear(r_dim, h))
                r_layers.append(activation_fn)
                r_dim = h
            r_layers.append(nn.Linear(r_dim, num_actions))
            self.residual_mlp = nn.Sequential(*r_layers)
            if zero_init_residual_last:
                last_lin = self.residual_mlp[-1]
                if isinstance(last_lin, nn.Linear):
                    nn.init.zeros_(last_lin.weight)
                    nn.init.zeros_(last_lin.bias)
            print(
                f"Actor residual MLP: input_dim={actor_input_dim} → {residual_mlp_hidden_dims} → {num_actions}"
            )
        else:
            self.residual_mlp = None  # type: ignore[assignment]

        # ---- Critic MLP ----
        critic_layers = []
        prev_dim = num_critic_obs
        for hidden_dim in critic_hidden_dims:
            critic_layers.append(nn.Linear(prev_dim, hidden_dim))
            critic_layers.append(activation_fn)
            prev_dim = hidden_dim
        critic_layers.append(nn.Linear(prev_dim, 1))
        self.critic = nn.Sequential(*critic_layers)

        # ---- 打印模型结构 ----
        total_params = sum(p.numel() for p in self.parameters())
        encoder_params = sum(p.numel() for p in self.history_encoder.parameters()) + sum(p.numel() for p in self.command_encoder.parameters())
        critic_params = sum(p.numel() for p in self.critic.parameters())
        actor_params = total_params - encoder_params - critic_params

        print("=" * 60)
        print("TransformerActorCritic")
        print("=" * 60)
        print(f"  HistoryEncoder: obs_dim={proprio_dim}, emb_dim={emb_dim}, "
              f"seq_len={history_length}, num_layers={num_layers}, nhead={nhead}")
        print(f"    {self.history_encoder}")
        print(f"  CommandEncoder: cmd_dim={cmd_per_frame_dim}, emb_dim={emb_dim}, "
              f"window_len={cmd_window_len}, nhead={nhead}")
        print(f"    {self.command_encoder}")
        if use_moe:
            print(f"  MoELayer: {self.moe_layer}")
            print(f"  ActorHead: {self.actor_head}")
        else:
            print(f"  Actor: {self.actor}")
        if use_actor_residual:
            print(f"  ResidualMLP: {self.residual_mlp}")
        print(f"  Critic: {self.critic}")
        print("-" * 60)
        print(f"  Params — encoder: {encoder_params:,}  actor: {actor_params:,}  "
              f"critic: {critic_params:,}  total: {total_params:,}")
        print("=" * 60)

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

        if use_actor_residual:
            ckpt = (pretrained_checkpoint_path or "").strip()
            if not ckpt:
                raise ValueError(
                    "use_actor_residual=True 需要设置 pretrained_checkpoint_path（预训练 .pt 路径）。"
                )
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"pretrained_checkpoint_path 不存在: {ckpt}")
            self.load_pretrained_and_freeze_actor_backbone(ckpt, strict=pretrained_load_strict)

    def load_pretrained_and_freeze_actor_backbone(
        self, checkpoint_path: str, strict: bool = False
    ) -> None:
        """从 runner 保存的 checkpoint 加载整网权重，然后冻结除 critic、residual_mlp、动作噪声外的 actor 主干。

        适用于 ``use_actor_residual=True``：动作均值 = 冻结的预训练 actor 输出 + ``residual_mlp(actor_input)``。
        """
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
        if not isinstance(state_dict, dict):
            raise TypeError(f"无法从 checkpoint 解析 state_dict: {checkpoint_path}")
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        # 直接调用 nn.Module.load_state_dict，避免自定义 load_state_dict 的返回值与 MoE 日志干扰首次加载
        incompat = super(TransformerActorCritic, self).load_state_dict(state_dict, strict=strict)
        missing = getattr(incompat, "missing_keys", []) or []
        unexpected = getattr(incompat, "unexpected_keys", []) or []
        if missing:
            print(
                f"[ActorResidual] missing keys ({len(missing)}): "
                f"{missing[:8]}{'...' if len(missing) > 8 else ''}"
            )
        if unexpected:
            print(
                f"[ActorResidual] unexpected keys ({len(unexpected)}): "
                f"{unexpected[:8]}{'...' if len(unexpected) > 8 else ''}"
            )
        self._freeze_actor_backbone_parameters()
        # 供 OnPolicyRunner 从同一 .pt 恢复 EmpiricalNormalization，使冻结 actor 的输入分布与预训练一致
        self._actor_residual_pretrained_path = checkpoint_path
        print(
            f"[ActorResidual] 已加载并冻结 actor 主干（编码器 + 原 actor），"
            f"critic / residual_mlp / 动作 std 仍训练。checkpoint={checkpoint_path}"
        )

    def _freeze_actor_backbone_parameters(self) -> None:
        """冻结 HistoryEncoder、CommandEncoder、原 Actor（含 MoE+head），不冻结 critic、residual_mlp、std/log_std。"""
        for module in (self.history_encoder, self.command_encoder):
            for p in module.parameters():
                p.requires_grad = False
        if self.use_moe:
            for p in self.moe_layer.parameters():
                p.requires_grad = False
            for p in self.actor_head.parameters():
                p.requires_grad = False
        else:
            for p in self.actor.parameters():
                p.requires_grad = False
        self._actor_backbone_frozen = True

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

    def _encode(self, observations: torch.Tensor):
        """编码观测，返回 (actor_input, router_input)。"""
        proprio_history, proprio_current, cmd_window = self._split_obs(observations)
        dynamics_embed = self.history_encoder(proprio_history)
        cmd_embed = self.command_encoder(dynamics_embed, cmd_window)
        actor_input = torch.cat([proprio_current, dynamics_embed, cmd_embed], dim=-1)
        return actor_input, cmd_embed

    def _base_actor_forward(self, actor_input: torch.Tensor, router_input: torch.Tensor) -> torch.Tensor:
        """预训练 actor 主干输出（不含残差）。"""
        if self.use_moe:
            h = self.moe_layer(actor_input, router_input=router_input)
            return self.actor_head(h)
        return self.actor(actor_input)

    def _actor_forward(self, actor_input: torch.Tensor, router_input: torch.Tensor) -> torch.Tensor:
        """Actor 输出：可选为 冻结主干 + 可训练残差 MLP。"""
        if not self.use_actor_residual:
            return self._base_actor_forward(actor_input, router_input)
        assert self.residual_mlp is not None
        with torch.no_grad():
            base = self._base_actor_forward(actor_input, router_input)
        delta = self.residual_mlp(actor_input)
        return base + delta

    def _compute_actor_input(self, observations: torch.Tensor) -> torch.Tensor:
        """兼容旧接口：编码观测 → 拼接 actor 输入。"""
        actor_input, _ = self._encode(observations)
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
        actor_input, router_input = self._encode(observations)
        mean = self._actor_forward(actor_input, router_input)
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
        actor_input, router_input = self._encode(observations)
        return self._actor_forward(actor_input, router_input)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)

    def load_state_dict(self, state_dict, strict=True):
        # Resume 时确保 MoE 专家参数被正确加载
        moe_keys = []
        if self.use_moe and hasattr(self, "moe_layer"):
            moe_keys = [k for k in state_dict if k.startswith("moe_layer.")]
            print(f"moe_keys: {moe_keys}")
            if not moe_keys:
                # 兼容 DDP 的 "module." 前缀
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
                moe_keys = [k for k in state_dict if k.startswith("moe_layer.")]
            if moe_keys:
                expert_w2_pre = self.moe_layer.expert_w2.data.norm().item()
                expert_w1_pre = self.moe_layer.expert_w1.data.norm().item()
        super().load_state_dict(state_dict, strict=strict)
        if self.use_moe and hasattr(self, "moe_layer") and moe_keys:
            expert_w2_post = self.moe_layer.expert_w2.data.norm().item()
            expert_w1_post = self.moe_layer.expert_w1.data.norm().item()
            print(
                f"[Resume] MoE loaded: expert_w1 {expert_w1_pre:.4f}->{expert_w1_post:.4f}, "
                f"expert_w2 {expert_w2_pre:.4f}->{expert_w2_post:.4f}"
            )
        return True
