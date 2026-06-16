# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from whole_body_tracking.rsl_rl.utils import resolve_nn_activation


class MultiCriticActorCritic(nn.Module):
    """共享 actor + 共享 critic trunk + 多 value head（按奖励组）。"""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        num_critics,
        actor_hidden_dims=(256, 256, 256),
        critic_hidden_dims=(256, 256, 256),
        critic_head_hidden_dims=(128,),
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        if kwargs:
            print(
                "MultiCriticActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        activation_fn = resolve_nn_activation(activation)

        actor_layers: list[nn.Module] = []
        actor_layers.append(nn.Linear(num_actor_obs, actor_hidden_dims[0]))
        actor_layers.append(activation_fn)
        for i in range(len(actor_hidden_dims)):
            if i == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i + 1]))
                actor_layers.append(activation_fn)
        self.actor = nn.Sequential(*actor_layers)

        shared_layers: list[nn.Module] = []
        in_dim = num_critic_obs
        for i, hidden_dim in enumerate(critic_hidden_dims):
            shared_layers.append(nn.Linear(in_dim, hidden_dim))
            if i < len(critic_hidden_dims) - 1:
                shared_layers.append(activation_fn)
            in_dim = hidden_dim
        self.shared_trunk = nn.Sequential(*shared_layers)

        self.critic_heads = nn.ModuleList()
        for _ in range(num_critics):
            head_layers: list[nn.Module] = []
            head_in = critic_hidden_dims[-1]
            for hidden_dim in critic_head_hidden_dims:
                head_layers.extend([nn.Linear(head_in, hidden_dim), activation_fn])
                head_in = hidden_dim
            head_layers.append(nn.Linear(head_in, 1))
            self.critic_heads.append(nn.Sequential(*head_layers))

        self.noise_std_type = noise_std_type
        if self.noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        elif self.noise_std_type == "log":
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}")

        self.distribution = None
        Normal.set_default_validate_args(False)

        print(f"MultiCritic Actor MLP: {self.actor}")
        print(f"MultiCritic shared trunk: {self.shared_trunk}")
        print(f"MultiCritic heads ({num_critics}): {self.critic_heads}")

    def reset(self, dones=None):
        pass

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
        mean = self.actor(observations)
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        else:
            std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(observations)

    def evaluate(self, critic_observations, **kwargs):
        shared = self.shared_trunk(critic_observations)
        return torch.cat([head(shared) for head in self.critic_heads], dim=-1)
