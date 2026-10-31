# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import os
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from itertools import chain

from whole_body_tracking.rsl_rl.modules import ActorCritic
from whole_body_tracking.rsl_rl.modules.rnd import RandomNetworkDistillation
from whole_body_tracking.rsl_rl.storage import RolloutStorage
from whole_body_tracking.rsl_rl.utils import string_to_callable
from whole_body_tracking.rsl_rl.utils.performance import all_finite
import numpy as np


class AnomalyLogger:
    """把训练过程中出现的 NaN/Inf 异常事件写入文本文件，路径与 TensorBoard 日志保持一致。

    每张 GPU 独立写自己的 ``anomaly_log_rank{N}.txt``，方便多卡对比定位问题 rank。
    文件按行追加，使用行缓冲（line-buffered），训练崩溃时仍能读到最后写入的内容。
    """

    def __init__(self, log_dir: str, rank: int, batch_finite_checks: bool = False) -> None:
        os.makedirs(log_dir, exist_ok=True)
        self.batch_finite_checks = batch_finite_checks
        self.rank = rank
        self.path = os.path.join(log_dir, f"anomaly_log_rank{rank}.txt")
        self._f = open(self.path, "a", buffering=1)
        self._f.write(f"\n{'='*80}\n")
        self._f.write(f"[AnomalyLogger] started  {datetime.now().isoformat()}  rank={rank}\n")
        self._f.write(f"{'='*80}\n\n")

    # ── 内部工具 ─────────────────────────────────────────────────────────────
    @staticmethod
    def _ts() -> str:
        return datetime.now().strftime("%H:%M:%S.%f")[:-3]

    @staticmethod
    def _tstat(name: str, t: torch.Tensor | None) -> str:
        """返回张量的统计摘要字符串，只在调用时计算（不在每个 mini-batch 常驻）。"""
        if t is None:
            return f"  {name}: None"
        with torch.no_grad():
            total = t.numel()
            n_bad = int((~torch.isfinite(t)).sum().item())
            finite = t[torch.isfinite(t)]
            if n_bad > 0:
                if finite.numel() > 0:
                    return (
                        f"  {name}: {n_bad}/{total} NaN/Inf"
                        f"  finite=[{finite.min():.4g}, {finite.max():.4g}]"
                        f"  mean={finite.mean():.4g}"
                    )
                return f"  {name}: all {total} NaN/Inf"
            return (
                f"  {name}: OK  [{t.min():.4g}, {t.max():.4g}]"
                f"  mean={t.mean():.4g}  std={t.std():.4g}"
            )

    # ── 公共日志接口 ──────────────────────────────────────────────────────────
    def write(self, text: str) -> None:
        self._f.write(text + "\n")

    def log_minibatch_anomaly(
        self,
        *,
        ppo_iter: int,
        epoch_idx: int,
        mb_idx: int,
        # 输入张量
        obs_batch: torch.Tensor,
        advantages_batch: torch.Tensor,
        returns_batch: torch.Tensor,
        old_log_prob_batch: torch.Tensor,
        actions_batch: torch.Tensor,
        # 前向输出
        action_mean: torch.Tensor | None,
        action_std: torch.Tensor | None,
        log_prob: torch.Tensor | None,
        # 各 loss 分量（标量张量或 float）
        loss_components: dict,
        # 决策
        decision: str,
    ) -> None:
        hdr = (
            f"[{self._ts()}] ANOMALY  iter={ppo_iter} epoch={epoch_idx} mb={mb_idx}"
            f"  rank={self.rank}"
        )
        lines = [hdr, "  ─── 输入张量 ───────────────────────────────"]
        lines += [
            self._tstat("obs_batch        ", obs_batch),
            self._tstat("advantages_batch ", advantages_batch),
            self._tstat("returns_batch    ", returns_batch),
            self._tstat("old_log_prob     ", old_log_prob_batch),
            self._tstat("actions_batch    ", actions_batch),
        ]
        lines.append("  ─── 前向输出 ───────────────────────────────")
        lines += [
            self._tstat("action_mean      ", action_mean),
            self._tstat("action_std       ", action_std),
            self._tstat("log_prob         ", log_prob),
        ]
        lines.append("  ─── Loss 分量 ──────────────────────────────")
        for k, v in loss_components.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            lines.append(f"  {k:<24s}: {v}")
        lines.append(f"  ─── 决策: {decision}")
        self.write("\n".join(lines) + "\n")

    def log_grad_anomaly(
        self,
        *,
        ppo_iter: int,
        epoch_idx: int,
        mb_idx: int,
        named_params: list[tuple[str, torch.Tensor]],
        decision: str,
    ) -> None:
        """记录梯度 NaN/Inf 事件，列出问题参数名称、形状和梯度统计。"""
        hdr = (
            f"[{self._ts()}] GRAD-ANOMALY  iter={ppo_iter} epoch={epoch_idx} mb={mb_idx}"
            f"  rank={self.rank}"
        )
        lines = [hdr, "  ─── 问题参数 (grad NaN/Inf) ────────────────"]
        for name, param in named_params:
            if param.grad is None:
                continue
            g = param.grad
            n_bad = int((~torch.isfinite(g)).sum().item())
            if n_bad > 0:
                finite_g = g[torch.isfinite(g)]
                g_norm = g.norm().item()
                lines.append(
                    f"  {name:<55s}  shape={list(param.shape)}"
                    f"  bad={n_bad}/{g.numel()}"
                    f"  grad_norm={g_norm:.4g}"
                    + (
                        f"  finite_grad=[{finite_g.min():.4g}, {finite_g.max():.4g}]"
                        if finite_g.numel() > 0
                        else ""
                    )
                )
        lines.append(f"  ─── 决策: {decision}")
        self.write("\n".join(lines) + "\n")

    def log_post_step_anomaly(
        self,
        *,
        ppo_iter: int,
        epoch_idx: int,
        mb_idx: int,
        named_params: list[tuple[str, torch.Tensor]],
    ) -> None:
        """记录 optimizer.step() 后参数里出现 NaN/Inf 的情况。"""
        if self.batch_finite_checks and all_finite(param.detach() for _, param in named_params):
            return
        bad_params = [
            (name, param)
            for name, param in named_params
            if not torch.isfinite(param.data).all()
        ]
        if not bad_params:
            return
        hdr = (
            f"[{self._ts()}] POST-STEP-ANOMALY  iter={ppo_iter} epoch={epoch_idx} mb={mb_idx}"
            f"  rank={self.rank}"
        )
        lines = [hdr, "  ─── 参数值 NaN/Inf (optimizer step 后) ────"]
        for name, param in bad_params:
            d = param.data
            n_bad = int((~torch.isfinite(d)).sum().item())
            lines.append(
                f"  {name:<55s}  shape={list(param.shape)}"
                f"  bad={n_bad}/{d.numel()}"
            )
        self.write("\n".join(lines) + "\n")

    def log_simple(self, tag: str, msg: str) -> None:
        self.write(f"[{self._ts()}] {tag}  {msg}")

    def __del__(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


class PPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    policy: ActorCritic
    """The actor critic module."""

    def __init__(
        self,
        policy,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
        sym_loss = False,
        obs_permutation = None,
        act_permutation = None,
        frame_stack = 15,
        sym_coef = 1.0,
        value_update_freq = 1,
        motion_reconstruction_coef: float = 0.0,
        critic_learning_rate: float | None = None,
        adaptive_lr_min: float = 5e-5,
        adaptive_lr_max: float = 1e-2,
        actor_std_clamp_min: float | None = None,
        actor_std_clamp_max: float | None = None,
        max_grad_norm_critic: float | None = None,
        cycle_consistency_coef: float = 0.0,
        codebook_entropy_coef: float = 0.0,
        codebook_entropy_temperature: float | None = None,
        entropy_coef_final: float | None = None,
        entropy_decay_start_iter: int = 0,
        entropy_decay_iters: int = 0,
        optimize_input_grad: bool = False,
        batch_finite_checks: bool = False,
        prune_unused_buffers: bool = False,
    ):
        # device-related parameters
        print("======ppo device ",device)
        self.device = device
        self.optimize_input_grad = optimize_input_grad
        self.batch_finite_checks = batch_finite_checks
        self.prune_unused_buffers = prune_unused_buffers
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_cfg.get("learning_rate", 1e-3))
            print("rnd net", self.rnd)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        self.sym_loss = sym_loss
        self.sym_coef = sym_coef
        if self.sym_loss:
            self.act_perm_mat = torch.zeros((len(act_permutation), len(act_permutation))).cuda()
            for i, perm in enumerate(act_permutation):
                self.act_perm_mat[int(abs(perm))][i] = np.sign(perm) 
            obs_permutation_stack = []
            for i in range(frame_stack):
                for p in obs_permutation:
                    obs_permutation_stack.append(np.sign(p)*(abs(p)+i*len(obs_permutation)))  
            self.obs_perm_mat = torch.zeros((len(obs_permutation_stack), len(obs_permutation_stack))).cuda()
            for i, perm in enumerate(obs_permutation_stack):
                self.obs_perm_mat[int(abs(perm))][i] = np.sign(perm)  

        # PPO components
        self.policy = policy
        self.policy.to(self.device)
        # 按模块归属拆分 actor / critic 参数，便于分别使用独立优化器、学习率与梯度裁剪阈值
        critic_param_ids = set()
        if getattr(self.policy, "critic", None) is not None:
            critic_param_ids = set(id(p) for p in self.policy.critic.parameters())
        elif getattr(self.policy, "shared_trunk", None) is not None:
            critic_param_ids = set(id(p) for p in self.policy.shared_trunk.parameters())
            if getattr(self.policy, "critic_heads", None) is not None:
                for head in self.policy.critic_heads:
                    critic_param_ids.update(id(p) for p in head.parameters())
        elif getattr(self.policy, "critic_heads", None) is not None:
            for head in self.policy.critic_heads:
                critic_param_ids.update(id(p) for p in head.parameters())
        self.actor_params = [p for p in self.policy.parameters() if id(p) not in critic_param_ids]
        self.critic_params = [p for p in self.policy.parameters() if id(p) in critic_param_ids]
        self.critic_learning_rate = critic_learning_rate if critic_learning_rate is not None else learning_rate
        self.actor_optimizer = optim.AdamW(self.actor_params, lr=learning_rate)
        self.critic_optimizer = optim.AdamW(self.critic_params, lr=self.critic_learning_rate)
        self.adaptive_lr_min = adaptive_lr_min
        self.adaptive_lr_max = adaptive_lr_max
        self.actor_std_clamp_min = actor_std_clamp_min
        self.actor_std_clamp_max = actor_std_clamp_max
        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.entropy_coef_init = entropy_coef
        self.entropy_coef_final = entropy_coef_final
        self.entropy_decay_start_iter = int(entropy_decay_start_iter)
        self.entropy_decay_iters = int(entropy_decay_iters)
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        # Critic 参数量远小于 actor，若与 actor 共用一个 clip_grad_norm，联合 norm 会被 actor 主导、
        # critic 实际未被缩放；此外 SONIC 习惯把 actor 的 clip 压得较狠（如 0.1），但 critic 需要更大的
        # 步长，独立阈值可避免 value 训练被 actor 的 clip 带偏。缺省沿用 ``max_grad_norm`` 保持向后兼容。
        self.max_grad_norm_critic = (
            max_grad_norm_critic if max_grad_norm_critic is not None else max_grad_norm
        )
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.update_step = 0
        self.value_update_freq: int = value_update_freq
        self.motion_reconstruction_coef = motion_reconstruction_coef
        self.cycle_consistency_coef = cycle_consistency_coef
        self.codebook_entropy_coef = codebook_entropy_coef
        self.codebook_entropy_temperature = codebook_entropy_temperature
        if hasattr(self.policy, "_track_codebook_entropy"):
            self.policy._track_codebook_entropy = self.codebook_entropy_coef > 0.0
        print("cirtic update freq:", self.value_update_freq)
        if self.motion_reconstruction_coef > 0.0:
            print("motion_reconstruction_coef:", self.motion_reconstruction_coef)
        if self.cycle_consistency_coef > 0.0:
            print("cycle_consistency_coef:", self.cycle_consistency_coef)
        if self.codebook_entropy_coef > 0.0:
            print(
                "codebook_entropy_coef:", self.codebook_entropy_coef,
                "temperature:", self.codebook_entropy_temperature,
            )

        self.gradient_penalty_coef_schedule = [0.001, 0.006, 500, 2000]
        self.counter = 0
        # 优化选项：减少 gradient penalty 计算开销
        self.gradient_penalty_enabled = False  # 是否启用 gradient penalty
        self.gradient_penalty_freq = 2  # 每隔 N 个 mini-batch 计算一次（1=每次都计算）
        self.gradient_penalty_sample_ratio = 0.5  # 只对部分样本计算（1.0=全部，0.5=一半）
        # ── value-loss 幅值守卫 ─────────────────────────────────────────────────────────
        # critic 偶发单步发散（value_loss 暴涨数个量级）会通过下一轮 GAE bootstrap 污染 advantage，
        # 进而打崩 actor。这里维护 value_loss 的 EMA，当某 mini-batch 的 value_loss 远超 EMA 时，
        # 判定为异常并跳过该步 optimizer，阻断 critic 继续发散与对 actor 的传染。
        self.value_loss_guard_enabled = True
        self.value_loss_guard_factor = 100.0   # vl > factor × EMA 视为爆炸
        self.value_loss_guard_stale_ratio = 10.0  # EMA < vl/ratio 视为滞后，重同步不拦截
        self.value_loss_guard_abs_max = 1.0e4  # 仅对 vl 低于此值的 stale-EMA 重同步
        self.value_loss_guard_warmup = 50      # 预热 value 更新步数
        self.value_loss_guard_ema_decay = 0.99
        self.value_loss_ema: float | None = None
        self._value_loss_guard_count = 0
        self._value_loss_guard_skips = 0

    def reset_value_loss_guard(self) -> None:
        """resume / 新 run 时重置 EMA，避免旧尺度 EMA 误触发守卫。"""
        self.value_loss_ema = None
        self._value_loss_guard_count = 0
        self._value_loss_guard_skips = 0
        # 异常日志记录器，由 runner 调用 set_log_dir() 后初始化
        self._anomaly_logger: AnomalyLogger | None = None
        
    def _update_value_loss_guard(self, value_loss: torch.Tensor) -> bool:
        """value-loss 幅值守卫：判断本 mini-batch 是否异常，并维护正常值的 EMA。

        返回 ``True`` 表示 value_loss 远超历史 EMA（critic 疑似单步发散），调用方应跳过该步
        optimizer，阻断 critic 继续发散并经下一轮 GAE 污染 actor。仅用正常值更新 EMA，
        避免异常值把基线抬高而失去后续检测灵敏度。
        """
        if not self.value_loss_guard_enabled:
            return False
        vl = float(value_loss.detach())
        # 非有限交给既有 loss NaN 守卫处理，这里只管"有限但过大"
        if not math.isfinite(vl):
            return False
        is_anomaly = False
        if self.value_loss_ema is not None and self._value_loss_guard_count >= self.value_loss_guard_warmup:
            ema = max(self.value_loss_ema, 1e-6)
            # 1) EMA 严重滞后（常见于 resume 后 value_loss 量级变化）：重同步，不拦截
            if (
                self.value_loss_ema < vl / self.value_loss_guard_stale_ratio
                and vl < self.value_loss_guard_abs_max
            ):
                self.value_loss_ema = vl
                self._value_loss_guard_count += 1
                return False
            # 2) 相对 EMA 的单步爆炸（如 1e7 级 spike）
            if vl > self.value_loss_guard_factor * ema:
                is_anomaly = True
        if not is_anomaly:
            if self.value_loss_ema is None:
                self.value_loss_ema = vl
            else:
                d = self.value_loss_guard_ema_decay
                self.value_loss_ema = d * self.value_loss_ema + (1.0 - d) * vl
            self._value_loss_guard_count += 1
        return is_anomaly

    def set_log_dir(self, log_dir: str | None, rank: int = 0) -> None:
        """由 OnPolicyRunner 在 __init__ 结束后调用，初始化异常日志文件。

        每张 GPU 写各自的 anomaly_log_rank{N}.txt，方便多卡对比问题来源。
        """
        if log_dir is None:
            return
        self._anomaly_logger = AnomalyLogger(
            log_dir=log_dir, rank=rank, batch_finite_checks=self.batch_finite_checks
        )
        print(f"[PPO][rank={rank}] AnomalyLogger → {self._anomaly_logger.path}")

    # ------------------------------------------------------------------
    # 默认空钩子：可由子类（如 ``AMPPPO``）覆盖。这样 runner 可以无差别调用，
    # 而不需要做 isinstance 判断，老 PPO 行为完全不变。
    # ------------------------------------------------------------------
    def bind_env(self, env) -> None:
        """让算法持有 env 引用（基类无操作）。"""
        return None

    def amp_step(self, env, dones=None) -> torch.Tensor | None:
        """返回当前步要追加到 reward 的 AMP 风格奖励；基类返回 ``None`` 表示不启用。"""
        return None

    def update_amp(self) -> dict:
        """训练 AMP 判别器并返回 log 字典；基类返回空 dict。"""
        return {}

    def extra_state_dict(self) -> dict:
        """子类可附带额外状态供 runner ``save()`` 持久化（如判别器权重）。"""
        return {}

    def load_extra_state_dict(self, state: dict) -> None:
        """与 ``extra_state_dict`` 对偶；基类无操作。"""
        return None

    def init_storage(
        self,
        training_type,
        num_envs,
        num_transitions_per_env,
        actor_obs_shape,
        critic_obs_shape,
        actions_shape,
        clean_command_shape=None,
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        if self.prune_unused_buffers and self.motion_reconstruction_coef <= 0 and self.cycle_consistency_coef <= 0:
            clean_command_shape = None
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            clean_command_shape,
            self.device,
            store_next_privileged_observations=not self.prune_unused_buffers,
        )

    def act(self, obs, critic_obs, clean_command_obs=None):
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        self.transition.privileged_observations = critic_obs
        if clean_command_obs is not None and (
            not self.prune_unused_buffers or self.storage.clean_command_observations is not None
        ):
            self.transition.clean_command_observations = clean_command_obs.detach()
        else:
            self.transition.clean_command_observations = None
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, next_critic_obs=None):
        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Record next privileged observations for auxiliary losses (e.g., predicting next frame body pos)
        if next_critic_obs is not None and self.storage.store_next_privileged_observations:
            self.transition.next_privileged_observations = next_critic_obs.clone()
        
        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Obtain curiosity gates / observations from infos
            rnd_state = infos["observations"]["rnd_state"]
            # Compute the intrinsic rewards
            # note: rnd_state is the gated_state after normalization if normalization is used
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards
            # Record the curiosity gates
            self.transition.rnd_state = rnd_state.clone()

        # Bootstrapping on time outs
        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, last_critic_obs):
        # compute value for the last step
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def _calc_grad_penalty(self, obs_batch, actions_log_prob_batch):
        # 移除 create_graph=True 以避免与高效 attention 的二阶导数冲突
        # gradient penalty 只需要计算一阶梯度即可
        # 使用 retain_graph=True 以保留计算图，供后续 loss.backward() 使用
        grad_log_prob = torch.autograd.grad(actions_log_prob_batch.sum(), obs_batch, create_graph=False, retain_graph=True)[0]
        gradient_penalty_loss = torch.sum(torch.square(grad_log_prob), dim=-1).mean()
        return gradient_penalty_loss

    def update(self):  # noqa: C901
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_gradient_penalty_loss = 0
        mean_moe_balance_loss = 0
        mean_motion_recon_loss = 0.0
        mean_cycle_loss = 0.0
        mean_codebook_entropy_loss = 0.0
        track_motion_recon = self.motion_reconstruction_coef > 0.0 and callable(
            getattr(self.policy, "motion_reconstruction_loss", None)
        )
        track_cycle = self.cycle_consistency_coef > 0.0 and callable(
            getattr(self.policy, "cycle_consistency_loss", None)
        )
        track_codebook_entropy = self.codebook_entropy_coef > 0.0 and callable(
            getattr(self.policy, "codebook_entropy_loss", None)
        )
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        # -- Symmetry loss
        if self.sym_loss:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        _local_step = 0  # 当前 update() 内的 mini-batch 计数，用于计算 epoch/mb 坐标
        _clean_cmd_update_debug = track_motion_recon or track_cycle

        # iterate over batches
        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
            rnd_state_batch,
            next_critic_obs_batch,
            clean_command_batch,
        ) in generator:

            # epoch/mini-batch 坐标（用于异常日志定位）
            _epoch_idx = _local_step // self.num_mini_batches
            _mb_idx = _local_step % self.num_mini_batches

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # buffer 中极少数 NaN/Inf：回报/优势已处理；观测来自仿真偶发非有限时若不清理会污染
            # actor/critic/motion_recon 前向，使 surrogate/value/motion 整 batch 的 mean 变 NaN。
            with torch.no_grad():
                returns_batch = torch.nan_to_num(returns_batch, nan=0.0, posinf=50.0, neginf=-50.0)
                advantages_batch = torch.nan_to_num(advantages_batch, nan=0.0, posinf=50.0, neginf=-50.0)
                target_values_batch = torch.nan_to_num(target_values_batch, nan=0.0, posinf=50.0, neginf=-50.0)
                obs_batch = torch.nan_to_num(obs_batch, nan=0.0, posinf=50.0, neginf=-50.0).clamp(
                    -50.0, 50.0
                )
                critic_obs_batch = torch.nan_to_num(
                    critic_obs_batch, nan=0.0, posinf=50.0, neginf=-50.0
                ).clamp(-50.0, 50.0)
                if next_critic_obs_batch is not None:
                    next_critic_obs_batch = torch.nan_to_num(
                        next_critic_obs_batch, nan=0.0, posinf=50.0, neginf=-50.0
                    ).clamp(-50.0, 50.0)
                actions_batch = torch.nan_to_num(actions_batch, nan=0.0, posinf=50.0, neginf=-50.0).clamp(
                    -50.0, 50.0
                )
                old_actions_log_prob_batch = torch.nan_to_num(
                    old_actions_log_prob_batch, nan=0.0, posinf=50.0, neginf=-50.0
                ).clamp(-50.0, 50.0)

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    _adv_std = advantages_batch.std()
                    if torch.isfinite(_adv_std) and _adv_std > 1e-8:
                        advantages_batch = (advantages_batch - advantages_batch.mean()) / (_adv_std + 1e-8)
                    else:
                        advantages_batch = torch.zeros_like(advantages_batch)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            needs_input_grad = self.gradient_penalty_enabled and self.counter > self.gradient_penalty_coef_schedule[2]
            if not self.optimize_input_grad or needs_input_grad:
                obs_est_batch = obs_batch.clone().requires_grad_()
            else:
                obs_est_batch = obs_batch
            self.policy.act(obs_est_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # ── 前向异常检测（不计算 stats，只做 isfinite 判断，开销极小）─────────────────
            _fwd_has_anomaly = not all_finite((mu_batch, actions_log_prob_batch, sigma_batch)) if self.batch_finite_checks else (
                not torch.isfinite(mu_batch).all()
                or not torch.isfinite(actions_log_prob_batch).all()
                or not torch.isfinite(sigma_batch).all()
            )

            # Calculate the gradient penalty loss (优化：减少计算频率和样本数)
            gradient_stage = min(max(float(self.counter - self.gradient_penalty_coef_schedule[2]) / float(self.gradient_penalty_coef_schedule[3]), 0.0), 1.0)
            gradient_penalty_coef = gradient_stage * (self.gradient_penalty_coef_schedule[1] - self.gradient_penalty_coef_schedule[0]) + self.gradient_penalty_coef_schedule[0]
            if self.gradient_penalty_enabled and (self.counter > self.gradient_penalty_coef_schedule[2]):
                gradient_penalty_loss = self._calc_grad_penalty(obs_est_batch, actions_log_prob_batch)
            else:
                gradient_penalty_loss = torch.tensor(0.0, device=obs_est_batch.device)

            # Perform symmetric augmentation
            symmetry_loss = 0 
            if self.sym_loss:
                mirror_obs = torch.matmul(obs_batch,self.obs_perm_mat)
                mirror_act = self.policy.actor(mirror_obs)
                m_mirror_act = torch.matmul(mirror_act,self.act_perm_mat)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(mu_batch, m_mirror_act)

            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate
                    # Perform this adaptation only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(self.adaptive_lr_min, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(self.adaptive_lr_max, self.learning_rate * 1.5)
                        self.learning_rate = max(
                            self.adaptive_lr_min, min(self.adaptive_lr_max, self.learning_rate)
                        )

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # 仅调整 actor LR；critic 保持固定 critic_learning_rate（与 SONIC Table 4 一致）
                    for param_group in self.actor_optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
                    for param_group in self.critic_optimizer.param_groups:
                        param_group["lr"] = self.critic_learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # value-loss 幅值守卫：本 mini-batch value_loss 是否异常偏大（需跳过 optimizer step）
            _value_loss_anomaly = False
            if self.update_step % self.value_update_freq == 0 :
                # -- critic
                value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                        -self.clip_param, self.clip_param
                    )
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()
                _value_loss_anomaly = self._update_value_loss_guard(value_loss)
                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
            else :
                loss = surrogate_loss - self.entropy_coef * entropy_batch.mean()

            if self.sym_loss:
                loss += self.sym_coef * symmetry_loss
    
            # Gradient penalty loss
            gradient_penalty_term = gradient_penalty_coef * gradient_penalty_loss
            loss += gradient_penalty_term

            # MoE load balance loss
            moe_balance_loss = torch.tensor(0.0, device=self.device)
            if hasattr(self.policy, 'moe_layer'):
                moe_balance_loss = self.policy.moe_layer.aux_loss
                loss += moe_balance_loss

            z_cached = getattr(self.policy, "_last_motion_token", None)

            # SONIC-style motion reconstruction L_recon：E(g_noisy) → D(z) ≈ g_clean（去噪重建）
            motion_recon_loss = torch.tensor(0.0, device=self.device)
            if track_motion_recon:
                motion_recon_loss = self.policy.motion_reconstruction_loss(
                    obs_batch, motion_token=z_cached, cmd_flat_clean=clean_command_batch
                )
                loss += self.motion_reconstruction_coef * motion_recon_loss
                if _clean_cmd_update_debug and _epoch_idx == 0 and _mb_idx == 0:
                    policy = self.policy
                    if hasattr(policy, "_split_obs"):
                        _, cmd_noisy = policy._split_obs(obs_batch)
                        cmd_noisy = cmd_noisy.reshape(cmd_noisy.shape[0], -1)
                        if clean_command_batch is not None:
                            cmd_clean = clean_command_batch.reshape(clean_command_batch.shape[0], -1)
                            diff = (cmd_noisy - cmd_clean).abs()
                            print(
                                "[clean_command][ppo_update] "
                                f"clean_command_batch OK, shape={tuple(clean_command_batch.shape)} "
                                f"|noisy-clean| mean={diff.mean().item():.6f} max={diff.max().item():.6f} "
                                f"motion_recon_loss={motion_recon_loss.item():.6f}"
                            )
                        else:
                            print(
                                "[clean_command][ppo_update] WARNING: clean_command_batch is None; "
                                f"L_recon falls back to noisy cmd, motion_recon_loss={motion_recon_loss.item():.6f}"
                            )
                    _clean_cmd_update_debug = False

            # FSQ codebook 利用率熵正则：读 policy 在 act 路径 snapshot 的 pre-FSQ tanh(z)，
            # 与后面 cycle 中的二次 encode 解耦，故先于 cycle 调用更直观（实际顺序无关）。
            codebook_entropy_loss = torch.tensor(0.0, device=self.device)
            if track_codebook_entropy:
                codebook_entropy_loss = self.policy.codebook_entropy_loss(
                    temperature=self.codebook_entropy_temperature
                )
                loss += self.codebook_entropy_coef * codebook_entropy_loss

            # Cycle consistency：z = E(g_noisy) → ĝ = D(z) → ẑ = E(ĝ) → g̃ = D(ẑ)，监督目标 g_clean。
            cycle_loss = torch.tensor(0.0, device=self.device)
            if track_cycle:
                cycle_loss = self.policy.cycle_consistency_loss(
                    obs_batch, motion_token=z_cached, cmd_flat_clean=clean_command_batch
                )
                loss += self.cycle_consistency_coef * cycle_loss

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # ── NaN/Inf guard：检查本卡 loss 是否有限 ────────────────────────────────────
            # !! 重要：多卡场景下绝对不能用 continue 跳过 reduce_parameters()。
            # 因为 reduce_parameters() 内部包含 all_reduce 集合通信，所有 rank 必须同步调用。
            # 若某卡 continue 跳过，其他卡在 all_reduce 时会等待 / 错配下一轮通信，导致梯度混乱。
            # 正确做法：本卡 loss 非有限 → 跳过 backward，把零梯度送入 reduce_parameters()，
            # 通过 local_bad=True 让全局 bad_flag 通知所有卡跳过 optimizer step。
            _loss_has_anomaly = not torch.isfinite(loss)
            # 跳过本步 optimizer 的统一标志：loss 非有限 或 value_loss 幅值异常
            _skip_step = _loss_has_anomaly or _value_loss_anomaly
            if _value_loss_anomaly:
                self._value_loss_guard_skips += 1
                print(
                    f"[PPO][rank={self.gpu_global_rank}] update_step={self.update_step}: "
                    f"value_loss={value_loss.item():.3g} >> EMA({self.value_loss_ema:.3g})×"
                    f"{self.value_loss_guard_factor:.0f} — skip optimizer step "
                    f"(total skips={self._value_loss_guard_skips})."
                )

            if _fwd_has_anomaly or _loss_has_anomaly:
                # 仅在检测到异常时才计算详细 stats（避免正常 mini-batch 多余开销）
                if self._anomaly_logger is not None:
                    _lc: dict = {
                        "surrogate_loss    ": surrogate_loss.item(),
                        "entropy           ": entropy_batch.mean().item(),
                        "gradient_penalty  ": gradient_penalty_loss.item(),
                        "motion_recon      ": motion_recon_loss.item() if track_motion_recon else 0.0,
                        "cycle_consistency ": cycle_loss.item() if track_cycle else 0.0,
                        "codebook_entropy  ": codebook_entropy_loss.item() if track_codebook_entropy else 0.0,
                        "moe_balance       ": moe_balance_loss.item(),
                        "total_loss        ": loss.item(),
                    }
                    if self.update_step % self.value_update_freq == 0:
                        _lc["value_loss        "] = value_loss.item()
                    _decision = (
                        "skip_backward; zero_grad→reduce→skip_step (loss not finite)"
                        if _loss_has_anomaly
                        else "continue despite fwd anomaly (loss finite)"
                    )
                    self._anomaly_logger.log_minibatch_anomaly(
                        ppo_iter=self.counter,
                        epoch_idx=_epoch_idx,
                        mb_idx=_mb_idx,
                        obs_batch=obs_batch,
                        advantages_batch=advantages_batch,
                        returns_batch=returns_batch,
                        old_log_prob_batch=old_actions_log_prob_batch,
                        actions_batch=actions_batch,
                        action_mean=mu_batch,
                        action_std=sigma_batch,
                        log_prob=actions_log_prob_batch,
                        loss_components=_lc,
                        decision=_decision,
                    )
                if _loss_has_anomaly:
                    print(
                        f"[PPO][rank={self.gpu_global_rank}] update_step={self.update_step}: "
                        f"loss={loss.item()} is not finite — zero_grad, skip backward & optimizer step."
                    )

            # Compute the gradients
            # -- For PPO
            # set_to_none=False：保持 grad 为零张量而非 None，使多卡 all_reduce 向量尺寸一致
            self.actor_optimizer.zero_grad(set_to_none=False)
            self.critic_optimizer.zero_grad(set_to_none=False)
            if not _skip_step:
                loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad(set_to_none=False)  # type: ignore
                if not _skip_step:
                    rnd_loss.backward()

            # Collect gradients from all GPUs
            # local_bad=True 时：reduce_parameters 把本卡的坏信号通过 all_reduce 广播给所有卡
            grads_ok = True
            if self.is_multi_gpu:
                grads_ok = self.reduce_parameters(local_bad=_skip_step)
                if not grads_ok and self._anomaly_logger is not None:
                    _reason = (
                        f"rank={self.gpu_global_rank} local_bad={_skip_step} "
                        "(loss not finite / value_loss anomaly / NaN grad on some rank), skip optimizer step"
                    )
                    self._anomaly_logger.log_grad_anomaly(
                        ppo_iter=self.counter,
                        epoch_idx=_epoch_idx,
                        mb_idx=_mb_idx,
                        named_params=list(self.policy.named_parameters()),
                        decision=_reason,
                    )

            # ── 单卡模式：裁剪前检查本地梯度 ──────────────────────────────────────────────
            if not self.is_multi_gpu:
                if _skip_step:
                    grads_ok = False
                else:
                    parameters_to_check = self.policy.parameters()
                    if self.batch_finite_checks and all_finite(p.grad for p in self.policy.parameters()):
                        parameters_to_check = ()
                    for param in parameters_to_check:
                        if param.grad is not None and not torch.isfinite(param.grad).all():
                            grads_ok = False
                            if self._anomaly_logger is not None:
                                self._anomaly_logger.log_grad_anomaly(
                                    ppo_iter=self.counter,
                                    epoch_idx=_epoch_idx,
                                    mb_idx=_mb_idx,
                                    named_params=list(self.policy.named_parameters()),
                                    decision="NaN/Inf gradient detected (single-GPU), skip optimizer step",
                                )
                            print(
                                f"[PPO] update_step={self.update_step}: "
                                f"NaN/Inf gradient detected (single-GPU), skip optimizer step."
                            )
                            self.actor_optimizer.zero_grad(set_to_none=False)
                            self.critic_optimizer.zero_grad(set_to_none=False)
                            break

            if grads_ok:
                # Apply the gradients
                # 分组裁剪：各组按自身 L2 范数独立缩放，避免参数量大的 actor 支配联合 clip 尺度（SONIC
                # actor ~ 数千万 vs critic ~ 百万），进而让 critic 梯度在 ``max_grad_norm`` 很小时几乎未被
                # 有效更新。两组都返回裁剪前的范数，方便后续按需日志化。
                nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm_critic)
                self.actor_optimizer.step()
                if self.update_step % self.value_update_freq == 0:
                    self.critic_optimizer.step()
                # -- For RND
                if self.rnd_optimizer:
                    self.rnd_optimizer.step()

                # ── 对角 std / log_std：每次 optimizer step 后立即钳回合法区间并消除 NaN/Inf。
                # Adam 的自适应矩估计在梯度突变时可能把 std 更新为负值或 NaN，
                # 前向的 set_std() 是亡羊补牢；此处是更早的兜底，防止坏值传播到下一次前向。
                smin = self.actor_std_clamp_min if self.actor_std_clamp_min is not None else 1e-6
                smax = self.actor_std_clamp_max if self.actor_std_clamp_max is not None else 10.0
                with torch.no_grad():
                    if hasattr(self.policy, "std"):
                        self.policy.std.data = torch.nan_to_num(
                            self.policy.std.data, nan=smin, posinf=smax, neginf=smin
                        )
                        self.policy.std.clamp_(smin, smax)
                    elif hasattr(self.policy, "log_std"):
                        lmin = math.log(smin) if smin > 0 else -20.0
                        lmax = math.log(smax) if smax > 0 else 5.0
                        self.policy.log_std.data = torch.nan_to_num(
                            self.policy.log_std.data, nan=math.log(smin), posinf=lmax, neginf=lmin
                        )
                        self.policy.log_std.clamp_(lmin, lmax)

                # ── post-step 参数异常检测（只在 logger 存在时，避免每步迭代 named_parameters）
                if self._anomaly_logger is not None:
                    self._anomaly_logger.log_post_step_anomaly(
                        ppo_iter=self.counter,
                        epoch_idx=_epoch_idx,
                        mb_idx=_mb_idx,
                        named_params=list(self.policy.named_parameters()),
                    )

            # Preserve Python-float accumulation precision; transfer once per update when enabled.
            def logging_value(value):
                if not isinstance(value, torch.Tensor):
                    value = torch.tensor(value, device=self.device)
                value = torch.nan_to_num(value.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                return value.to(dtype=torch.float64) if self.batch_finite_checks else float(value.item())

            if self.update_step % self.value_update_freq == 0:
                mean_value_loss += logging_value(value_loss)
            mean_surrogate_loss += logging_value(surrogate_loss)
            mean_entropy += logging_value(entropy_batch.mean())
            mean_gradient_penalty_loss += logging_value(gradient_penalty_loss)
            mean_moe_balance_loss += logging_value(moe_balance_loss)
            if track_motion_recon:
                mean_motion_recon_loss += logging_value(motion_recon_loss)
            if track_cycle:
                mean_cycle_loss += logging_value(cycle_loss)
            if track_codebook_entropy:
                mean_codebook_entropy_loss += logging_value(codebook_entropy_loss)
            if mean_rnd_loss is not None:
                mean_rnd_loss += logging_value(rnd_loss)
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += logging_value(symmetry_loss)

            _local_step += 1
            self.update_step += 1
        if self.batch_finite_checks:
            values = [mean_value_loss, mean_surrogate_loss, mean_entropy, mean_gradient_penalty_loss,
                      mean_moe_balance_loss, mean_motion_recon_loss, mean_cycle_loss,
                      mean_codebook_entropy_loss, mean_rnd_loss, mean_symmetry_loss]
            scalars = torch.stack([
                value if isinstance(value, torch.Tensor)
                else torch.tensor(0.0 if value is None else value, dtype=torch.float64, device=self.device)
                for value in values
            ]).tolist()
            (mean_value_loss, mean_surrogate_loss, mean_entropy, mean_gradient_penalty_loss,
             mean_moe_balance_loss, mean_motion_recon_loss, mean_cycle_loss,
             mean_codebook_entropy_loss) = scalars[:8]
            if mean_rnd_loss is not None:
                mean_rnd_loss = scalars[8]
            if mean_symmetry_loss is not None:
                mean_symmetry_loss = scalars[9]
        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_gradient_penalty_loss /= num_updates
        mean_moe_balance_loss /= num_updates
        if track_motion_recon:
            mean_motion_recon_loss /= num_updates
        if track_cycle:
            mean_cycle_loss /= num_updates
        if track_codebook_entropy:
            mean_codebook_entropy_loss /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- Clear the storage
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "gradient_penalty": mean_gradient_penalty_loss,
            "gradient_penalty_coef": gradient_penalty_coef,
            "moe_balance": mean_moe_balance_loss,
            "motion_reconstruction": mean_motion_recon_loss if track_motion_recon else 0.0,
            "cycle_consistency": mean_cycle_loss if track_cycle else 0.0,
            "codebook_entropy": mean_codebook_entropy_loss if track_codebook_entropy else 0.0,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.sym_loss:
            loss_dict["symmetry"] = mean_symmetry_loss
        self.counter += 1
        return loss_dict

    def set_learning_iteration(self, it: int) -> None:
        """按全局迭代数更新熵系数（续训时 ``it`` 来自 checkpoint，调度不会从头开始）。"""
        if self.entropy_coef_final is None:
            return
        progress = it - self.entropy_decay_start_iter
        if progress < 0:
            self.entropy_coef = self.entropy_coef_init
        elif progress >= self.entropy_decay_iters:
            self.entropy_coef = self.entropy_coef_final
        else:
            frac = progress / self.entropy_decay_iters
            self.entropy_coef = self.entropy_coef_init + frac * (self.entropy_coef_final - self.entropy_coef_init)

    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self, local_bad: bool = False) -> bool:
        """Collect gradients from all GPUs and average them.

        Args:
            local_bad: 若调用方已在 backward 前检测到本卡 loss 非有限并跳过了 backward，
                       传入 True，使本卡通过 bad_flag all_reduce 通知所有卡跳过 optimizer step。
                       这样保证集合通信调用次数在所有 rank 上完全一致。

        Returns:
            True if gradients are valid (finite) after reduction; False if NaN/Inf were detected
            and the caller should skip the optimizer step.
        """
        # ── Step-1: 本卡梯度自检：记录并清零 NaN/Inf 梯度，避免污染其他卡 ────────────────
        # local_bad 由调用方预设（例如 loss 非有限时跳过 backward，此时梯度全为零但逻辑上"坏"）
        local_has_bad = local_bad
        _bad_named: list[tuple[str, torch.Tensor]] = []
        named_grad_params = list(self.policy.named_parameters())
        if self.rnd:
            named_grad_params += [(f"rnd.{name}", param) for name, param in self.rnd.named_parameters()]
        if self.batch_finite_checks and all_finite(param.grad for _, param in named_grad_params):
            named_grad_params = []
        for name, param in named_grad_params:
            if param.grad is not None and not torch.isfinite(param.grad).all():
                local_has_bad = True
                _bad_named.append((name, param))
                param.grad.data.zero_()

        if local_has_bad and self._anomaly_logger is not None:
            _bad_names_str = ", ".join(n for n, _ in _bad_named[:20])
            _reason = (
                f"rank={self.gpu_global_rank}  loss_not_finite={local_bad}"
                + (
                    f"  {len(_bad_named)} params with NaN/Inf grad (zeroed)"
                    f"  params=[{_bad_names_str}{'...' if len(_bad_named) > 20 else ''}]"
                    if _bad_named
                    else "  (no NaN grad params, bad flag from loss)"
                )
            )
            self._anomaly_logger.log_simple("GRAD-NaN-LOCAL", _reason)

        # ── Step-2: 全局广播"是否有坏卡"，任意一卡有问题则所有卡跳过本次更新 ───────────
        # 所有 rank 必须调用此 all_reduce（包括 loss 非有限跳过 backward 的 rank）
        bad_flag = torch.tensor(1.0 if local_has_bad else 0.0, device=self.device)
        torch.distributed.all_reduce(bad_flag, op=torch.distributed.ReduceOp.MAX)
        if bad_flag.item() > 0.0:
            # 某卡梯度异常：本次规约后仍做同步（把清零梯度规约过去），但通知调用方跳过 step
            grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
            if self.rnd:
                grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
            if grads:
                all_grads = torch.cat(grads)
                torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
                all_grads /= self.gpu_world_size
                all_params = self.policy.parameters()
                if self.rnd:
                    all_params = chain(all_params, self.rnd.parameters())
                offset = 0
                for param in all_params:
                    if param.grad is not None:
                        numel = param.numel()
                        param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                        offset += numel
            print(f"[PPO][rank={self.gpu_global_rank}] NaN/Inf grad detected (local={local_has_bad}), skip optimizer step.")
            return False

        # ── Step-3: 正常规约 ──────────────────────────────────────────────────────────────
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                offset += numel
        return True
