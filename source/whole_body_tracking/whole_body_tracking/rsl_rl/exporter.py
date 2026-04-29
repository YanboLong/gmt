# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
import os
import torch


def export_policy_as_jit(policy: object, normalizer: object | None, path: str, filename="policy.pt"):
    """Export policy into a Torch JIT file.

    Args:
        policy: The policy torch module.
        normalizer: The empirical normalizer module. If None, Identity is used.
        path: The path to the saving directory.
        filename: The name of exported JIT file. Defaults to "policy.pt".
    """
    if hasattr(policy, "encoder_layers") and hasattr(policy, "future_command_mlp"):
        policy_exporter = _TorchPolicyExporterTransformer1(policy, normalizer)
    elif hasattr(policy, "history_encoder") and hasattr(policy, "command_encoder"):
        policy_exporter = _TorchPolicyExporterTransformer(policy, normalizer)
    elif hasattr(policy, "robot_encoder"):
        policy_exporter = _TorchPolicyExporterSonic(policy, normalizer)
    else:
        policy_exporter = _TorchPolicyExporter(policy, normalizer)
    policy_exporter.export(path, filename)


def export_policy_as_onnx(
    policy: object, path: str, normalizer: object | None = None, filename="policy.onnx", verbose=False
):
    """Export policy into a Torch ONNX file.

    Args:
        policy: The policy torch module.
        normalizer: The empirical normalizer module. If None, Identity is used.
        path: The path to the saving directory.
        filename: The name of exported ONNX file. Defaults to "policy.onnx".
        verbose: Whether to print the model summary. Defaults to False.
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    if hasattr(policy, "encoder_layers") and hasattr(policy, "future_command_mlp"):
        policy_exporter = _OnnxPolicyExporterTransformer1(policy, normalizer, verbose)
    elif hasattr(policy, "history_encoder") and hasattr(policy, "command_encoder"):
        policy_exporter = _OnnxPolicyExporterTransformer(policy, normalizer, verbose)
    elif hasattr(policy, "robot_encoder"):
        policy_exporter = _OnnxPolicyExporterSonic(policy, normalizer, verbose)
    elif hasattr(policy, "long_history") or hasattr(policy, "long_history_mixer"):
        policy_exporter = _OnnxPolicyExporterDh(policy, normalizer, verbose)
    elif hasattr(policy, "vae"):
        policy_exporter = _OnnxPolicyExporterDWAQ(policy, normalizer, verbose)
    else:
        policy_exporter = _OnnxPolicyExporter(policy, normalizer, verbose)
    policy_exporter.export(path, filename)


"""
Helper Classes - Private.
"""


class _TorchPolicyExporter(torch.nn.Module):
    """Exporter of actor-critic into JIT file."""

    def __init__(self, policy, normalizer=None):
        super().__init__()
        self.is_recurrent = policy.is_recurrent
        # copy policy parameters
        if hasattr(policy, "actor"):
            self.actor = copy.deepcopy(policy.actor)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_a.rnn)
        elif hasattr(policy, "student"):
            self.actor = copy.deepcopy(policy.student)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_s.rnn)
        else:
            raise ValueError("Policy does not have an actor/student module.")
        # set up recurrent network
        if self.is_recurrent:
            self.rnn.cpu()
            self.register_buffer("hidden_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))
            self.register_buffer("cell_state", torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size))
            self.forward = self.forward_lstm
            self.reset = self.reset_memory
        # copy normalizer if exists
        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def forward_lstm(self, x):
        x = self.normalizer(x)
        x, (h, c) = self.rnn(x.unsqueeze(0), (self.hidden_state, self.cell_state))
        self.hidden_state[:] = h
        self.cell_state[:] = c
        x = x.squeeze(0)
        return self.actor(x)

    def forward(self, x):
        return self.actor(self.normalizer(x))

    @torch.jit.export
    def reset(self):
        pass

    def reset_memory(self):
        self.hidden_state[:] = 0.0
        self.cell_state[:] = 0.0

    def export(self, path, filename):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, filename)
        self.to("cpu")
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)


class _TorchPolicyExporterTransformer(torch.nn.Module):
    """Exporter of Transformer-based actor-critic into JIT file."""

    def __init__(self, policy, normalizer=None):
        super().__init__()
        self.history_encoder = copy.deepcopy(policy.history_encoder)
        self.command_encoder = copy.deepcopy(policy.command_encoder)

        self.use_moe = getattr(policy, "use_moe", False)
        if self.use_moe:
            policy.moe_layer._aux_loss = None
            self.moe_layer = copy.deepcopy(policy.moe_layer)
            self.actor_head = copy.deepcopy(policy.actor_head)
        else:
            self.actor = copy.deepcopy(policy.actor)

        self.use_actor_residual = getattr(policy, "use_actor_residual", False)
        if self.use_actor_residual and getattr(policy, "residual_mlp", None) is not None:
            self.residual_mlp = copy.deepcopy(policy.residual_mlp)
        else:
            self.residual_mlp = None

        self.proprio_dim = policy.proprio_dim
        self.history_length = policy.history_length
        self.cmd_per_frame_dim = policy.cmd_per_frame_dim
        self.cmd_window_len = policy.cmd_window_len

        self.proprio_history_dim = self.history_length * self.proprio_dim
        self.cmd_window_flat_dim = self.cmd_window_len * self.cmd_per_frame_dim

        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def _split_obs(self, observations: torch.Tensor):
        idx = 0
        proprio_flat = observations[:, idx : idx + self.proprio_history_dim]
        proprio_history = proprio_flat.view(-1, self.history_length, self.proprio_dim)
        idx += self.proprio_history_dim
        proprio_current = proprio_history[:, -1, :]
        cmd_flat = observations[:, idx : idx + self.cmd_window_flat_dim]
        cmd_window = cmd_flat.view(-1, self.cmd_window_len, self.cmd_per_frame_dim)
        return proprio_history, proprio_current, cmd_window

    def forward(self, x):
        x = self.normalizer(x)
        proprio_history, proprio_current, cmd_window = self._split_obs(x)
        dynamics_embed = self.history_encoder(proprio_history)
        cmd_embed = self.command_encoder(dynamics_embed, cmd_window)
        actor_input = torch.cat([proprio_current, dynamics_embed, cmd_embed], dim=-1)
        if self.use_moe:
            h = self.moe_layer(actor_input, router_input=cmd_embed)
            base = self.actor_head(h)
        else:
            base = self.actor(actor_input)
        if self.use_actor_residual and self.residual_mlp is not None:
            return base + self.residual_mlp(actor_input)
        return base

    @torch.jit.export
    def reset(self):
        """重置函数（Transformer 不需要状态重置）"""
        pass

    def export(self, path, filename):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, filename)
        self.to("cpu")
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)


class _OnnxPolicyExporter(torch.nn.Module):
    """Exporter of actor-critic into ONNX file."""

    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.is_recurrent = policy.is_recurrent
        # copy policy parameters
        if hasattr(policy, "actor"):
            self.actor = copy.deepcopy(policy.actor)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_a.rnn)
        elif hasattr(policy, "student"):
            self.actor = copy.deepcopy(policy.student)
            if self.is_recurrent:
                self.rnn = copy.deepcopy(policy.memory_s.rnn)
        else:
            raise ValueError("Policy does not have an actor/student module.")
        # set up recurrent network
        if self.is_recurrent:
            self.rnn.cpu()
            self.forward = self.forward_lstm
        # copy normalizer if exists
        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def forward_lstm(self, x_in, h_in, c_in):
        x_in = self.normalizer(x_in)
        x, (h, c) = self.rnn(x_in.unsqueeze(0), (h_in, c_in))
        x = x.squeeze(0)
        return self.actor(x), h, c

    def forward(self, x):
        return self.actor(self.normalizer(x))

    def export(self, path, filename):
        self.to("cpu")
        if self.is_recurrent:
            obs = torch.zeros(1, self.rnn.input_size)
            h_in = torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
            c_in = torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
            actions, h_out, c_out = self(obs, h_in, c_in)
            torch.onnx.export(
                self,
                (obs, h_in, c_in),
                os.path.join(path, filename),
                export_params=True,
                opset_version=11,
                verbose=self.verbose,
                input_names=["obs", "h_in", "c_in"],
                output_names=["actions", "h_out", "c_out"],
                dynamic_axes={},
            )
        else:
            # 智能检测actor的输入维度
            if hasattr(self.actor, 'input_dim') and hasattr(self.actor, 'sequence_length'):
                # 对于TransformerActor
                input_features = self.actor.input_dim * self.actor.sequence_length
            elif hasattr(self.actor, '__getitem__') and hasattr(self.actor[0], 'in_features'):
                # 对于传统的Sequential MLP
                input_features = self.actor[0].in_features
            else:
                # 尝试通过模型的第一个Linear层推断
                for module in self.actor.modules():
                    if isinstance(module, torch.nn.Linear):
                        input_features = module.in_features
                        break
                else:
                    raise ValueError("无法推断actor网络的输入维度。请确保网络有Linear层或实现了input_dim和sequence_length属性。")
            
            obs = torch.zeros(1, input_features)
            torch.onnx.export(
                self,
                obs,
                os.path.join(path, filename),
                export_params=True,
                opset_version=14,
                verbose=self.verbose,
                input_names=["obs"],
                output_names=["actions"],
                dynamic_axes={},
            )

def _sonic_expected_policy_in_dim(policy: object) -> int:
    """与 ``SonicRobotMotionActorCritic`` 中 ``policy_in_dim``（actor 第一层 in_features）一致。"""
    current = int(policy.proprio_dim) if bool(getattr(policy, "include_proprio_current", False)) else 0
    hist_out = int(getattr(policy, "history_out_dim", policy.proprio_history_dim))
    tok = int(policy.token_out_dim)
    other = int(getattr(policy, "other_obs_dim", 0))
    return current + hist_out + tok + other


def _assert_sonic_policy_obs_matches_weights(policy: object) -> None:
    """Sonic 策略：标称 obs 切分须与网络权重一致，否则导出的 ONNX 输入维会错。

    期望展平 policy 输入维度 = ``proprio_history_dim + cmd_window_flat_dim + other_obs_dim``，
    且 ``robot_encoder.fc1.in_features == cmd_window_flat_dim``，
    ``actor.fc1.in_features`` 与 ``policy_in_dim`` 一致：
    ``flatten`` 时为 ``proprio_history_dim + token_out_dim + other_obs_dim``；
    ``cnn`` 时为 ``proprio_dim + history_out_dim + token_out_dim + other_obs_dim``（含当前帧拼接）。
    """
    enc_in = int(policy.robot_encoder.fc1.in_features)
    cfg_cmd = int(policy.cmd_window_flat_dim)
    if enc_in != cfg_cmd:
        raise ValueError(
            f"Sonic export: cmd_window_flat_dim ({cfg_cmd}) != robot_encoder.fc1.in_features ({enc_in}). "
            "Policy config 与 checkpoint 权重不一致，请勿导出。"
        )
    act_in = int(policy.actor.fc1.in_features)
    exp_in = _sonic_expected_policy_in_dim(policy)
    if act_in != exp_in:
        raise ValueError(
            f"Sonic export: actor.fc1.in_features ({act_in}) != expected policy_in_dim ({exp_in}). "
            "Policy 内部维度（本体历史 flatten/cnn、token、other_obs）与权重不一致，请勿导出。"
        )


class _OnnxPolicyExporterSonic(torch.nn.Module):
    """Export ``SonicRobotMotionActorCritic`` 确定性动作头：与 ``act_inference`` 一致。

    ``obs`` → 切分本体历史与命令窗 →（可选 CNN 历史编码 + 当前帧）→ ``robot_encoder``（含 FSQ）→ 拼接 token
    → ``SonicControlDecoder``。不包含 critic / 采样噪声，导出为动作均值，供部署推理。

    ONNX 输入 ``obs`` 形状为 ``[batch, proprio_history_dim + cmd_window_flat_dim + other_obs_dim]``，
    与训练时 policy 组观测展平长度一致；``history_encoder_type=='cnn'`` 时本体历史在图内经 CNN 压缩后再进 MLP。
    """

    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose
        _assert_sonic_policy_obs_matches_weights(policy)
        self.robot_encoder = copy.deepcopy(policy.robot_encoder)
        self.actor = copy.deepcopy(policy.actor)
        hist_enc = getattr(policy, "history_encoder", None)
        self.history_encoder = copy.deepcopy(hist_enc) if hist_enc is not None else None
        self.include_proprio_current = bool(getattr(policy, "include_proprio_current", False))
        self.proprio_dim = policy.proprio_dim
        self.history_length = policy.history_length
        self.cmd_per_frame_dim = policy.cmd_per_frame_dim
        self.cmd_window_len = policy.cmd_window_len
        self.proprio_history_dim = policy.proprio_history_dim
        self.cmd_window_flat_dim = policy.cmd_window_flat_dim
        self.other_obs_dim = int(getattr(policy, "other_obs_dim", 0))
        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def _split_obs(self, observations: torch.Tensor):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.normalizer(x)
        proprio_flat, cmd_flat, other_obs = self._split_obs(x)
        token = self.robot_encoder(cmd_flat)
        parts: list[torch.Tensor] = []
        if self.history_encoder is None:
            parts.append(proprio_flat)
        else:
            proprio_history = proprio_flat.view(-1, self.history_length, self.proprio_dim)
            history_feat = self.history_encoder(proprio_history)
            if self.include_proprio_current:
                parts.append(proprio_history[:, -1, :])
            parts.append(history_feat)
        parts.append(token)
        if other_obs is not None:
            parts.append(other_obs)
        actor_input = torch.cat(parts, dim=-1)
        return self.actor(actor_input)

    def export(self, path, filename):
        os.makedirs(path, exist_ok=True)
        self.to("cpu")
        # 与 __init__ 中校验一致；显式用 encoder 第一层输入维作为 cmd 展平长度（= cmd_window_flat_dim）
        input_features = (
            self.proprio_history_dim + self.robot_encoder.fc1.in_features + self.other_obs_dim
        )
        if self.verbose:
            extra = f", other={self.other_obs_dim}" if self.other_obs_dim else ""
            print(
                f"[Sonic ONNX] obs dim={input_features} "
                f"(proprio_hist={self.proprio_history_dim}, cmd_flat={self.robot_encoder.fc1.in_features}{extra})"
            )
        obs = torch.zeros(1, input_features)
        torch.onnx.export(
            self,
            obs,
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs"],
            output_names=["actions"],
            dynamic_axes={},
        )


class _TorchPolicyExporterSonic(_OnnxPolicyExporterSonic):
    """JIT 导出：与 ``_OnnxPolicyExporterSonic`` 同一计算图。"""

    def __init__(self, policy, normalizer=None):
        super().__init__(policy, normalizer, verbose=False)

    @torch.jit.export
    def reset(self):
        pass

    def export(self, path, filename):
        os.makedirs(path, exist_ok=True)
        out = os.path.join(path, filename)
        self.to("cpu")
        traced = torch.jit.script(self)
        traced.save(out)


class _OnnxPolicyExporterDWAQ(torch.nn.Module):
    """Exporter of actor-critic into ONNX file."""

    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.actor = copy.deepcopy(policy.actor)
        self.vae = copy.deepcopy(policy.vae)
        self.num_obs = policy.num_obs
        self.num_short_obs = policy.num_short_obs
        # copy normalizer if exists
        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def forward(self, x):
        observations = self.normalizer(x)
        short_history = observations[...,-self.num_short_obs:]
        z, est_state = self.vae.inference(observations)
        actor_obs = torch.cat((short_history, z, est_state),dim=-1)
        actions_mean = self.actor(actor_obs)
        return actions_mean, est_state

    def export(self, path, filename):
        self.to("cpu")
        input_features = self.num_obs
        obs = torch.zeros(1, input_features)
        torch.onnx.export(
            self,
            obs,
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs"],
            output_names=["actions", "es_state"],
            dynamic_axes={},
        )

class _OnnxPolicyExporterDh(torch.nn.Module):
    """Exporter of actor-critic into ONNX file."""

    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.actor = copy.deepcopy(policy.actor)
        self.use_cnn = policy.use_cnn
        if self.use_cnn:
            self.long_history = copy.deepcopy(policy.long_history)
        else:
            self.long_history_mixer = copy.deepcopy(policy.long_history_mixer)
        self.state_estimator = copy.deepcopy(policy.state_estimator)
        self.num_short_obs = policy.num_short_obs
        self.time_steps = policy.time_steps
        self.num_proprio_obs = policy.num_proprio_obs
        # copy normalizer if exists
        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def forward(self, x):
        observations = self.normalizer(x)
        short_history = observations[...,-self.num_short_obs:]
        x1 = observations.view(-1, self.time_steps, self.num_proprio_obs)
        if self.use_cnn:
            x1 = x1.transpose(1, 2) # 转置后形状变为 (batch_size, num_proprio_obs, num_long_history)
            compressed_long_history = self.long_history(x1)
        else:
            compressed_long_history = self.long_history_mixer(x1)
        es_state = self.state_estimator(compressed_long_history)
        actor_obs = torch.cat((short_history, es_state, compressed_long_history),dim=-1)
        
        actions_mean = self.actor(actor_obs)
        return actions_mean, es_state

    def export(self, path, filename):
        self.to("cpu")
        input_features = self.num_proprio_obs * self.time_steps
        obs = torch.zeros(1, input_features)
        torch.onnx.export(
            self,
            obs,
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs"],
            output_names=["actions", "es_state"],
            dynamic_axes={},
        )


class _OnnxPolicyExporterTransformer(torch.nn.Module):
    """Exporter of Transformer-based actor-critic into ONNX file."""

    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose

        self.history_encoder = copy.deepcopy(policy.history_encoder)
        self.command_encoder = copy.deepcopy(policy.command_encoder)

        self.use_moe = getattr(policy, "use_moe", False)
        if self.use_moe:
            # 清除计算图中的非叶张量，避免 deepcopy 报错
            policy.moe_layer._aux_loss = None
            self.moe_layer = copy.deepcopy(policy.moe_layer)
            self.actor_head = copy.deepcopy(policy.actor_head)
        else:
            self.actor = copy.deepcopy(policy.actor)

        self.use_actor_residual = getattr(policy, "use_actor_residual", False)
        if self.use_actor_residual and getattr(policy, "residual_mlp", None) is not None:
            self.residual_mlp = copy.deepcopy(policy.residual_mlp)
        else:
            self.residual_mlp = None

        self.proprio_dim = policy.proprio_dim
        self.history_length = policy.history_length
        self.cmd_per_frame_dim = policy.cmd_per_frame_dim
        self.cmd_window_len = policy.cmd_window_len
        self.other_obs_dim = policy.other_obs_dim
        self.proprio_history_dim = self.history_length * self.proprio_dim
        self.cmd_window_flat_dim = self.cmd_window_len * self.cmd_per_frame_dim

        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def _split_obs(self, observations: torch.Tensor):
        idx = 0
        proprio_flat = observations[:, idx : idx + self.proprio_history_dim]
        proprio_history = proprio_flat.view(-1, self.history_length, self.proprio_dim)
        idx += self.proprio_history_dim
        proprio_current = proprio_history[:, -1, :]
        cmd_flat = observations[:, idx : idx + self.cmd_window_flat_dim]
        cmd_window = cmd_flat.view(-1, self.cmd_window_len, self.cmd_per_frame_dim)
        idx += self.cmd_window_flat_dim
        if self.other_obs_dim > 0:
            other_obs = observations[:, idx :]
            proprio_current = torch.cat((proprio_current, other_obs), dim=-1)
        return proprio_history, proprio_current, cmd_window

    def forward(self, x):
        x = self.normalizer(x)
        proprio_history, proprio_current, cmd_window = self._split_obs(x)
        dynamics_embed = self.history_encoder(proprio_history)
        cmd_embed = self.command_encoder(dynamics_embed, cmd_window)
        actor_input = torch.cat([proprio_current, dynamics_embed, cmd_embed], dim=-1)
        if self.use_moe:
            h = self.moe_layer(actor_input, router_input=cmd_embed)
            base = self.actor_head(h)
        else:
            base = self.actor(actor_input)
        if self.use_actor_residual and self.residual_mlp is not None:
            return base + self.residual_mlp(actor_input)
        return base

    def export(self, path, filename):
        self.to("cpu")
        # 计算输入维度：proprio_history + cmd_window
        input_features = self.proprio_history_dim + self.cmd_window_flat_dim + self.other_obs_dim
        obs = torch.zeros(1, input_features)
        
        torch.onnx.export(
            self,
            obs,
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs"],
            output_names=["actions"],
            dynamic_axes={},
        )


class _TorchPolicyExporterTransformer1(torch.nn.Module):
    """Exporter of Transformer1ActorCritic into JIT file."""

    def __init__(self, policy, normalizer=None):
        super().__init__()
        self.obs_mlp = copy.deepcopy(policy.obs_mlp)
        self.command_mlp = copy.deepcopy(policy.command_mlp)
        self.future_command_mlp = copy.deepcopy(policy.future_command_mlp)
        self.history_mlp = copy.deepcopy(policy.history_mlp)
        self.positional_encoding = copy.deepcopy(policy.positional_encoding)
        self.encoder_layers = copy.deepcopy(policy.encoder_layers)
        self.output_projection = copy.deepcopy(policy.output_projection)
        self.actor = copy.deepcopy(policy.actor)

        self.proprio_dim = policy.proprio_dim
        self.history_length = policy.history_length
        self.cmd_per_frame_dim = policy.cmd_per_frame_dim
        self.cmd_window_len = policy.cmd_window_len
        self.proprio_history_dim = policy.proprio_history_dim
        self.cmd_window_flat_dim = policy.cmd_window_flat_dim

        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def forward(self, x):
        x = self.normalizer(x)
        proprio_flat = x[:, : self.proprio_history_dim]
        proprio_current = proprio_flat.view(-1, self.history_length, self.proprio_dim)[:, -1, :]
        cmd_flat = x[:, self.proprio_history_dim : self.proprio_history_dim + self.cmd_window_flat_dim]
        cmd_current = cmd_flat.view(-1, self.cmd_window_len, self.cmd_per_frame_dim)[:, 0, :]

        obs_emb = self.obs_mlp(proprio_current)
        cmd_emb = self.command_mlp(cmd_current)
        future_cmd_emb = self.future_command_mlp(cmd_flat)
        history_emb = self.history_mlp(proprio_flat)
        seq = torch.cat([
            obs_emb.unsqueeze(1),
            cmd_emb.unsqueeze(1),
            future_cmd_emb.unsqueeze(1),
            history_emb.unsqueeze(1),
        ], dim=1)
        seq = self.positional_encoding(seq)
        for layer in self.encoder_layers:
            seq = layer(seq)
        projected = self.output_projection(seq[:, 0, :])
        return self.actor(projected)

    @torch.jit.export
    def reset(self):
        pass

    def export(self, path, filename):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, filename)
        self.to("cpu")
        traced_script_module = torch.jit.script(self)
        traced_script_module.save(path)


class _OnnxPolicyExporterTransformer1(torch.nn.Module):
    """Exporter of Transformer1ActorCritic into ONNX file."""

    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose

        self.obs_mlp = copy.deepcopy(policy.obs_mlp)
        self.command_mlp = copy.deepcopy(policy.command_mlp)
        self.future_command_mlp = copy.deepcopy(policy.future_command_mlp)
        self.history_mlp = copy.deepcopy(policy.history_mlp)
        self.positional_encoding = copy.deepcopy(policy.positional_encoding)
        self.encoder_layers = copy.deepcopy(policy.encoder_layers)
        self.output_projection = copy.deepcopy(policy.output_projection)
        self.actor = copy.deepcopy(policy.actor)

        self.proprio_dim = policy.proprio_dim
        self.history_length = policy.history_length
        self.cmd_per_frame_dim = policy.cmd_per_frame_dim
        self.cmd_window_len = policy.cmd_window_len
        self.other_obs_dim = policy.other_obs_dim
        self.proprio_history_dim = policy.proprio_history_dim
        self.cmd_window_flat_dim = policy.cmd_window_flat_dim

        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def forward(self, x):
        x = self.normalizer(x)
        proprio_flat = x[:, : self.proprio_history_dim]
        proprio_current = proprio_flat.view(-1, self.history_length, self.proprio_dim)[:, -1, :]
        cmd_flat = x[:, self.proprio_history_dim : self.proprio_history_dim + self.cmd_window_flat_dim]
        cmd_current = cmd_flat.view(-1, self.cmd_window_len, self.cmd_per_frame_dim)[:, 0, :]

        obs_emb = self.obs_mlp(proprio_current)
        cmd_emb = self.command_mlp(cmd_current)
        future_cmd_emb = self.future_command_mlp(cmd_flat)
        history_emb = self.history_mlp(proprio_flat)
        seq = torch.cat([
            obs_emb.unsqueeze(1),
            cmd_emb.unsqueeze(1),
            future_cmd_emb.unsqueeze(1),
            history_emb.unsqueeze(1),
        ], dim=1)
        seq = self.positional_encoding(seq)
        for layer in self.encoder_layers:
            seq = layer(seq)
        projected = self.output_projection(seq[:, 0, :])
        return self.actor(projected)

    def export(self, path, filename):
        self.to("cpu")
        input_features = self.proprio_history_dim + self.cmd_window_flat_dim + self.other_obs_dim
        obs = torch.zeros(1, input_features)
        torch.onnx.export(
            self,
            obs,
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs"],
            output_names=["actions"],
            dynamic_axes={},
        )
