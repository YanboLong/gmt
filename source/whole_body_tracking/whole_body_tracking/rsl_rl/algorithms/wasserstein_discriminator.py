"""Wasserstein 判别器（MoE 头）—— 用于 AMP 风格奖励。

迁移自 ``legged_lab/legged_lab/rl/rsl_rl/algorithms/wasserstein_discriminator.py``，
做了如下轻量调整：
1. 去掉训练过程中无条件的 ``print``，所有日志走返回字典让上层选择是否写入 TB。
2. 兼容 ``EmpiricalNormalization``（外部负责调用 ``normalizer(state)``），自身不强制依赖。
3. ``predict_amp_reward`` 不再切换 ``train()/eval()``，由调用方控制（避免和 BN/Dropout 混淆，
   本判别器没有 BN/Dropout，因此安全）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import autograd


class WassersteinDiscriminator(nn.Module):
    """带软边界（tanh）+ 弱梯度惩罚 + MoE 头的 Wasserstein 判别器。"""

    def __init__(
        self,
        input_dim: int,
        amp_reward_coef: float,
        hidden_layer_sizes: list[int],
        device: str | torch.device,
        eta: float = 0.3,
        use_tanh: bool = True,
        num_heads: int = 4,
        gate_hidden: int = 128,
        gate_temp: float = 1.0,
        gate_entropy_coef: float = 1e-3,
        logit_reg_coef: float = 0.01,
        weight_decay_coef: float = 1e-4,
    ) -> None:
        super().__init__()

        self.device = device
        self.input_dim = input_dim
        self.eta = eta
        self.use_tanh = use_tanh
        self.num_heads = num_heads
        self.gate_temp = gate_temp
        self.gate_entropy_coef = gate_entropy_coef
        self.logit_reg_coef = logit_reg_coef
        self.weight_decay_coef = weight_decay_coef

        self.amp_reward_coef = amp_reward_coef

        # trunk: MLP + LeakyReLU
        amp_layers: list[nn.Module] = []
        curr_in_dim = input_dim
        for hidden_dim in hidden_layer_sizes:
            amp_layers.append(nn.Linear(curr_in_dim, hidden_dim))
            amp_layers.append(nn.LeakyReLU(0.2))
            curr_in_dim = hidden_dim
        self.trunk = nn.Sequential(*amp_layers).to(device)

        # K 个标量头 + gating 网络
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_layer_sizes[-1], 1) for _ in range(num_heads)]
        ).to(device)
        self.gate = nn.Sequential(
            nn.Linear(hidden_layer_sizes[-1], gate_hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(gate_hidden, num_heads),
        ).to(device)

        self._init_weights()
        self.trunk.train()
        self.heads.train()
        self.gate.train()

    def _init_weights(self) -> None:
        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("leaky_relu", 0.2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for head in self.heads:
            nn.init.xavier_normal_(head.weight, gain=0.02)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        for m in self.gate.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("leaky_relu", 0.2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward_heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        head_outs = torch.cat([head(h) for head in self.heads], dim=-1)  # [B, K]
        gate_logits = self.gate(h) / self.gate_temp
        gate_w = torch.softmax(gate_logits, dim=-1)  # [B, K]
        mixed = (gate_w * head_outs).sum(dim=-1, keepdim=True)  # [B, 1]
        return mixed, head_outs, gate_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed, _, _ = self.forward_heads(x)
        return mixed

    def forward_with_tanh(self, x: torch.Tensor) -> torch.Tensor:
        d = self.forward(x)
        if self.use_tanh:
            return torch.tanh(self.eta * d)
        return d

    # ------------------------------------------------------------------
    # Penalties
    # ------------------------------------------------------------------
    def compute_grad_penalty(
        self, expert_data: torch.Tensor, policy_data: torch.Tensor, lambda_: float = 10.0
    ) -> torch.Tensor:
        """弱梯度惩罚：max(0, ||∇D||_2 - 1)^2，并按 lambda_ 加权。"""
        alpha = torch.rand(expert_data.size(0), 1, device=expert_data.device)
        interpolates = alpha * expert_data + (1.0 - alpha) * policy_data
        interpolates.requires_grad_(True)
        disc_interpolates = self.forward(interpolates)
        gradients = autograd.grad(
            outputs=disc_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(disc_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradient_norm = gradients.norm(2, dim=1)
        penalty = torch.mean((torch.relu(gradient_norm - 1.0)).pow(2))
        return lambda_ * penalty

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    def compute_discriminator_loss(
        self,
        policy_states: torch.Tensor,
        expert_states: torch.Tensor,
        amp_grad_penalty_lambda: float = 10.0,
    ) -> dict:
        policy_d, _policy_heads, policy_gate = self.forward_heads(policy_states)
        expert_d, _expert_heads, expert_gate = self.forward_heads(expert_states)
        if self.use_tanh:
            policy_d = torch.tanh(self.eta * policy_d)
            expert_d = torch.tanh(self.eta * expert_d)

        # Wasserstein 主损失
        disc_loss = -torch.mean(expert_d) + torch.mean(policy_d)

        # 自适应梯度惩罚权重
        grad_penalty_lambda = amp_grad_penalty_lambda
        disc_diff = torch.abs(policy_d.mean() - expert_d.mean()).item()
        if disc_diff > 2.0:
            grad_penalty_lambda = amp_grad_penalty_lambda * 1.5
        elif disc_diff < 0.5:
            grad_penalty_lambda = amp_grad_penalty_lambda * 0.75

        disc_grad_penalty = self.compute_grad_penalty(
            expert_states, policy_states, grad_penalty_lambda
        )
        disc_loss = disc_loss + disc_grad_penalty

        # gate 熵正则
        if self.gate_entropy_coef > 0:
            ent_expert = -(expert_gate * expert_gate.clamp_min(1e-8).log()).sum(dim=-1).mean()
            ent_policy = -(policy_gate * policy_gate.clamp_min(1e-8).log()).sum(dim=-1).mean()
            gate_ent = 0.5 * (ent_expert + ent_policy)
            disc_loss = disc_loss - self.gate_entropy_coef * gate_ent

        # logit reg
        logit_weights = self.get_disc_logit_weights()
        disc_logit_loss = torch.sum(torch.square(logit_weights))
        disc_loss = disc_loss + self.logit_reg_coef * disc_logit_loss

        # weight decay
        disc_weights = torch.cat(self.get_disc_weights(), dim=-1)
        disc_weight_decay = torch.sum(torch.square(disc_weights))
        disc_loss = disc_loss + self.weight_decay_coef * disc_weight_decay

        return {
            "disc_loss": disc_loss,
            "disc_grad_penalty": disc_grad_penalty.detach(),
            "grad_penalty_lambda": grad_penalty_lambda,
            "policy_d": policy_d.mean().detach(),
            "expert_d": expert_d.mean().detach(),
            "policy_gate_mean": policy_gate.mean(dim=0).detach(),
            "expert_gate_mean": expert_gate.mean(dim=0).detach(),
        }

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_amp_reward(
        self, state: torch.Tensor, normalizer: torch.nn.Module | None = None
    ) -> torch.Tensor:
        """风格奖励：``r_S = amp_reward_coef * 2 * clamp(1 - 0.25 (tanh(η·D)-1)^2, 0, ∞)``。"""
        if normalizer is not None:
            state = normalizer(state)
        disc_logits = self.forward_with_tanh(state)
        disc_r = torch.clamp(1.0 - 0.25 * torch.square(disc_logits - 1.0), min=0.0)
        reward = self.amp_reward_coef * disc_r * 2.0
        return reward.squeeze(-1)

    # ------------------------------------------------------------------
    # Weight accessors
    # ------------------------------------------------------------------
    def get_disc_weights(self) -> list[torch.Tensor]:
        weights: list[torch.Tensor] = []
        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                weights.append(torch.flatten(m.weight))
        for head in self.heads:
            weights.append(torch.flatten(head.weight))
        for m in self.gate.modules():
            if isinstance(m, nn.Linear):
                weights.append(torch.flatten(m.weight))
        return weights

    def get_disc_logit_weights(self) -> torch.Tensor:
        return torch.cat([torch.flatten(head.weight) for head in self.heads], dim=0)
