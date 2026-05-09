# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain

from whole_body_tracking.rsl_rl.modules import ActorCritic
from whole_body_tracking.rsl_rl.modules.rnd import RandomNetworkDistillation
from whole_body_tracking.rsl_rl.storage import RolloutStorage
from whole_body_tracking.rsl_rl.utils import string_to_callable
import numpy as np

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
        body_pos_aux_coef: float = 0.0,
    ):
        # device-related parameters
        print("======ppo device ",device)
        self.device = device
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
        if hasattr(self.policy, "critic"):
            critic_param_ids = set(id(p) for p in self.policy.critic.parameters())
        elif hasattr(self.policy, "critic_heads"):
            for head in self.policy.critic_heads:
                critic_param_ids.update(id(p) for p in head.parameters())
        self.actor_params = [p for p in self.policy.parameters() if id(p) not in critic_param_ids]
        self.critic_params = [p for p in self.policy.parameters() if id(p) in critic_param_ids]
        self.critic_learning_rate = critic_learning_rate if critic_learning_rate is not None else learning_rate
        self.actor_optimizer = optim.Adam(self.actor_params, lr=learning_rate)
        self.critic_optimizer = optim.Adam(self.critic_params, lr=self.critic_learning_rate)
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
        self.body_pos_aux_coef = body_pos_aux_coef
        print("cirtic update freq:", self.value_update_freq)
        if self.motion_reconstruction_coef > 0.0:
            print("motion_reconstruction_coef:", self.motion_reconstruction_coef)
        if self.body_pos_aux_coef > 0.0:
            print("body_pos_aux_coef:", self.body_pos_aux_coef)

        self.gradient_penalty_coef_schedule = [0.001, 0.006, 500, 2000]
        self.counter = 0
        # 优化选项：减少 gradient penalty 计算开销
        self.gradient_penalty_enabled = False  # 是否启用 gradient penalty
        self.gradient_penalty_freq = 2  # 每隔 N 个 mini-batch 计算一次（1=每次都计算）
        self.gradient_penalty_sample_ratio = 0.5  # 只对部分样本计算（1.0=全部，0.5=一半）
        
    def init_storage(
        self, training_type, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, actions_shape
    ):
        # create memory for RND as well :)
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            actions_shape,
            rnd_state_shape,
            self.device,
        )

    def act(self, obs, critic_obs):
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
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos, next_critic_obs=None):
        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Record next privileged observations for auxiliary losses (e.g., predicting next frame body pos)
        if next_critic_obs is not None:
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
        mean_body_pos_aux_loss = 0.0
        track_motion_recon = self.motion_reconstruction_coef > 0.0 and callable(
            getattr(self.policy, "motion_reconstruction_loss", None)
        )
        track_body_pos_aux = self.body_pos_aux_coef > 0.0 and callable(
            getattr(self.policy, "body_pos_auxiliary_loss", None)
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
        ) in generator:

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            obs_est_batch = obs_batch.clone()     
            obs_est_batch.requires_grad_()
            self.policy.act(obs_est_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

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

            # SONIC-style motion reconstruction L_recon（复用 act/update_distribution 里已算的 z，避免同 mini-batch 二次过 encoder）
            motion_recon_loss = torch.tensor(0.0, device=self.device)
            if track_motion_recon:
                z_cached = getattr(self.policy, "_last_motion_token", None)
                motion_recon_loss = self.policy.motion_reconstruction_loss(obs_batch, motion_token=z_cached)
                loss += self.motion_reconstruction_coef * motion_recon_loss

            # 任务空间辅助损失：motion token 解码 motion_body_pos，history encoder 解码 robot_body_pos
            body_pos_aux_loss = torch.tensor(0.0, device=self.device)
            if track_body_pos_aux:
                z_cached = getattr(self.policy, "_last_motion_token", None)
                history_cached = getattr(self.policy, "_last_history_feature", None)
                body_pos_aux_loss = self.policy.body_pos_auxiliary_loss(
                    obs_batch,
                    critic_obs_batch,
                    motion_token=z_cached,
                    history_feature=history_cached,
                    next_critic_observations=next_critic_obs_batch,
                )
                loss += self.body_pos_aux_coef * body_pos_aux_loss

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients
            # -- For PPO
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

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

            # # 对角 std：每步后拉回合法区间并清理 NaN/Inf（与 Table 4 一致时由 cfg 指定上下界；未配置则用安全默认防止 Normal 崩溃）
            # smin = self.actor_std_clamp_min if self.actor_std_clamp_min is not None else 1e-6
            # smax = self.actor_std_clamp_max if self.actor_std_clamp_max is not None else 10.0
            # with torch.no_grad():
            #     if hasattr(self.policy, "std"):
            #         self.policy.std.data = torch.nan_to_num(
            #             self.policy.std.data, nan=0.05, posinf=smax, neginf=smin
            #         )
            #         self.policy.std.clamp_(smin, smax)
            #     elif hasattr(self.policy, "log_std"):
            #         lmin = math.log(smin) if smin > 0 else -20.0
            #         lmax = math.log(smax) if smax > 0 else 5.0
            #         self.policy.log_std.data = torch.nan_to_num(
            #             self.policy.log_std.data, nan=math.log(0.05), posinf=lmax, neginf=lmin
            #         )
            #         self.policy.log_std.clamp_(lmin, lmax)

            # Store the losses
            if self.update_step % self.value_update_freq == 0 :
                mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            mean_gradient_penalty_loss += gradient_penalty_loss.item()
            mean_moe_balance_loss += moe_balance_loss.item()
            if track_motion_recon:
                mean_motion_recon_loss += motion_recon_loss.item()
            if track_body_pos_aux:
                mean_body_pos_aux_loss += body_pos_aux_loss.item()

            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

            self.update_step += 1
        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_gradient_penalty_loss /= num_updates
        mean_moe_balance_loss /= num_updates
        if track_motion_recon:
            mean_motion_recon_loss /= num_updates
        if track_body_pos_aux:
            mean_body_pos_aux_loss /= num_updates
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
            "body_pos_aux": mean_body_pos_aux_loss if track_body_pos_aux else 0.0,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.sym_loss:
            loss_dict["symmetry"] = mean_symmetry_loss
        self.counter += 1
        return loss_dict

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

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
