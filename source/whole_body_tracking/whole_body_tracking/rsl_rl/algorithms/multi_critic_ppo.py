# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from whole_body_tracking.rsl_rl.algorithms.ppo import PPO
from whole_body_tracking.rsl_rl.storage.multi_critic_rollout_storage import MultiCriticRolloutStorage


class MultiCriticPPO(PPO):
    """多头 critic PPO：每组奖励独立 value head，policy advantage 为组加权合成。"""

    def __init__(self, policy, reward_group_weights: list[float], **kwargs):
        super().__init__(policy, **kwargs)
        self.reward_group_weights = reward_group_weights
        self.individual_critic_losses: list[float] = []
        self.transition = MultiCriticRolloutStorage.Transition()
        self._rebuild_critic_optimizer()

    def _rebuild_critic_optimizer(self) -> None:
        critic_param_ids: set[int] = set()
        if getattr(self.policy, "critic", None) is not None:
            critic_param_ids.update(id(p) for p in self.policy.critic.parameters())
        elif getattr(self.policy, "shared_trunk", None) is not None:
            critic_param_ids.update(id(p) for p in self.policy.shared_trunk.parameters())
            if getattr(self.policy, "critic_heads", None) is not None:
                for head in self.policy.critic_heads:
                    critic_param_ids.update(id(p) for p in head.parameters())
        self.actor_params = [p for p in self.policy.parameters() if id(p) not in critic_param_ids]
        self.critic_params = [p for p in self.policy.parameters() if id(p) in critic_param_ids]
        self.actor_optimizer = optim.AdamW(self.actor_params, lr=self.learning_rate)
        self.critic_optimizer = optim.AdamW(self.critic_params, lr=self.critic_learning_rate)

    def init_storage(
        self,
        training_type,
        num_envs,
        num_transitions_per_env,
        actor_obs_shape,
        critic_obs_shape,
        actions_shape,
        num_critics,
        reward_group_weights,
        clean_command_shape=None,
    ):
        if self.rnd:
            rnd_state_shape = [self.rnd.num_states]
        else:
            rnd_state_shape = None
        self.storage = MultiCriticRolloutStorage(
            training_type=training_type,
            num_envs=num_envs,
            num_transitions_per_env=num_transitions_per_env,
            obs_shape=actor_obs_shape,
            privileged_obs_shape=critic_obs_shape,
            actions_shape=actions_shape,
            num_critics=num_critics,
            reward_group_weights=reward_group_weights,
            rnd_state_shape=rnd_state_shape,
            clean_command_shape=clean_command_shape,
            device=self.device,
        )
        self.reward_group_weights = reward_group_weights

    def process_env_step(self, rewards, dones, infos, next_critic_obs=None, next_actor_obs=None):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        if next_actor_obs is not None:
            self.transition.next_observations = next_actor_obs.clone()
        elif self.transition.observations is not None:
            self.transition.next_observations = self.transition.observations.clone()
        if next_critic_obs is not None:
            self.transition.next_privileged_observations = next_critic_obs.clone()

        if self.rnd:
            rnd_state = infos["observations"]["rnd_state"]
            self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
            if self.transition.rewards.dim() == 1:
                self.transition.rewards += self.intrinsic_rewards
            else:
                self.transition.rewards += self.intrinsic_rewards.unsqueeze(-1)
            self.transition.rnd_state = rnd_state.clone()

        if "time_outs" in infos:
            timeouts = infos["time_outs"].unsqueeze(-1).to(self.device)
            self.transition.rewards += self.gamma * self.transition.values * timeouts

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def update(self):  # noqa: C901
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_motion_recon_loss = 0.0
        mean_body_pos_aux_loss = 0.0
        mean_cycle_loss = 0.0
        mean_codebook_entropy_loss = 0.0
        self.individual_critic_losses = []
        track_motion_recon = self.motion_reconstruction_coef > 0.0 and callable(
            getattr(self.policy, "motion_reconstruction_loss", None)
        )
        track_body_pos_aux = self.body_pos_aux_coef > 0.0 and callable(
            getattr(self.policy, "body_pos_auxiliary_loss", None)
        )
        track_cycle = self.cycle_consistency_coef > 0.0 and callable(
            getattr(self.policy, "cycle_consistency_loss", None)
        )
        track_codebook_entropy = self.codebook_entropy_coef > 0.0 and callable(
            getattr(self.policy, "codebook_entropy_loss", None)
        )

        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        num_updates = 0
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
            num_updates += 1
            obs_batch = torch.nan_to_num(obs_batch, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
            critic_obs_batch = torch.nan_to_num(critic_obs_batch, nan=0.0, posinf=50.0, neginf=-50.0).clamp(
                -50.0, 50.0
            )

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    adv_std = advantages_batch.std()
                    if torch.isfinite(adv_std) and adv_std > 1e-8:
                        advantages_batch = (advantages_batch - advantages_batch.mean()) / (adv_std + 1e-8)
                    else:
                        advantages_batch = torch.zeros_like(advantages_batch)

            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            entropy_batch = self.policy.entropy
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std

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
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(self.adaptive_lr_min, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(self.adaptive_lr_max, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.actor_optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            value_batch = self.policy.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            num_critics = value_batch.shape[-1]
            individual_value_losses = []
            total_value_loss = torch.tensor(0.0, device=self.device)
            for critic_idx in range(num_critics):
                value_i = value_batch[:, critic_idx]
                returns_i = returns_batch[:, critic_idx]
                target_values_i = target_values_batch[:, critic_idx]
                if self.use_clipped_value_loss:
                    value_clipped_i = target_values_i + (value_i - target_values_i).clamp(
                        -self.clip_param, self.clip_param
                    )
                    value_losses_i = (value_i - returns_i).pow(2)
                    value_losses_clipped_i = (value_clipped_i - returns_i).pow(2)
                    value_loss_i = torch.max(value_losses_i, value_losses_clipped_i).mean()
                else:
                    value_loss_i = (returns_i - value_i).pow(2).mean()
                value_loss_i = value_loss_i * self.reward_group_weights[critic_idx]
                individual_value_losses.append(value_loss_i.item())
                total_value_loss = total_value_loss + value_loss_i
            value_loss = total_value_loss / num_critics
            self.individual_critic_losses = individual_value_losses

            # value-loss 幅值守卫：critic 单步发散时跳过本步，阻断对 actor 的传染
            _value_loss_anomaly = self._update_value_loss_guard(value_loss)

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            z_cached = getattr(self.policy, "_last_motion_token", None)
            if track_motion_recon:
                motion_recon_loss = self.policy.motion_reconstruction_loss(
                    obs_batch, motion_token=z_cached, cmd_flat_clean=clean_command_batch
                )
                loss += self.motion_reconstruction_coef * motion_recon_loss
                mean_motion_recon_loss += motion_recon_loss.item()
            if track_body_pos_aux:
                history_cached = getattr(self.policy, "_last_history_feature", None)
                body_pos_aux_loss = self.policy.body_pos_auxiliary_loss(
                    obs_batch,
                    critic_obs_batch,
                    motion_token=z_cached,
                    history_feature=history_cached,
                    next_critic_observations=next_critic_obs_batch,
                )
                loss += self.body_pos_aux_coef * body_pos_aux_loss
                mean_body_pos_aux_loss += body_pos_aux_loss.item()
            if track_codebook_entropy:
                codebook_entropy_loss = self.policy.codebook_entropy_loss(
                    temperature=self.codebook_entropy_temperature
                )
                loss += self.codebook_entropy_coef * codebook_entropy_loss
                mean_codebook_entropy_loss += codebook_entropy_loss.item()
            if track_cycle:
                cycle_loss = self.policy.cycle_consistency_loss(
                    obs_batch, motion_token=z_cached, cmd_flat_clean=clean_command_batch
                )
                loss += self.cycle_consistency_coef * cycle_loss
                mean_cycle_loss += cycle_loss.item()

            # set_to_none=False：异常跳过时仍保留零梯度张量，保证多卡 all_reduce 尺寸一致
            self.actor_optimizer.zero_grad(set_to_none=False)
            self.critic_optimizer.zero_grad(set_to_none=False)
            if not _value_loss_anomaly:
                loss.backward()
            grads_ok = True
            if self.is_multi_gpu:
                # local_bad 经 all_reduce 广播：任一卡异常则所有卡一致跳过
                grads_ok = self.reduce_parameters(local_bad=_value_loss_anomaly)
            if _value_loss_anomaly:
                grads_ok = False
            if grads_ok:
                nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm_critic)
                self.actor_optimizer.step()
                self.critic_optimizer.step()
            elif _value_loss_anomaly:
                self._value_loss_guard_skips += 1
                print(
                    f"[MultiCriticPPO][rank={self.gpu_global_rank}] value_loss={value_loss.item():.3g} "
                    f">> EMA({self.value_loss_ema:.3g})×{self.value_loss_guard_factor:.0f} — skip optimizer step "
                    f"(guard skips={self._value_loss_guard_skips}).",
                    flush=True,
                )

            if self.actor_std_clamp_min is not None or self.actor_std_clamp_max is not None:
                with torch.no_grad():
                    if hasattr(self.policy, "std"):
                        if self.actor_std_clamp_min is not None:
                            self.policy.std.clamp_(min=self.actor_std_clamp_min)
                        if self.actor_std_clamp_max is not None:
                            self.policy.std.clamp_(max=self.actor_std_clamp_max)

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()

        self.storage.clear()
        if num_updates == 0:
            return {}
        result = {
            "value_function": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
        if track_motion_recon:
            result["motion_reconstruction"] = mean_motion_recon_loss / num_updates
        if track_body_pos_aux:
            result["body_pos_aux"] = mean_body_pos_aux_loss / num_updates
        if track_cycle:
            result["cycle_consistency"] = mean_cycle_loss / num_updates
        if track_codebook_entropy:
            result["codebook_entropy"] = mean_codebook_entropy_loss / num_updates
        return result
