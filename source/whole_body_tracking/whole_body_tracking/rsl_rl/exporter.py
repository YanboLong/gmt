# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import copy
import os
import torch


def export_onnx(model, args, f, **kwargs):
    """Export ONNX with Torch 2.11-compatible settings.

    The dynamo exporter only implements opset >= 18, then fails converting
    down to 11/14 (``No Adapter From Version $16 for Identity``). Force the
    legacy exporter at opset 18.
    """
    kwargs["opset_version"] = 18
    kwargs["dynamo"] = False
    if hasattr(model, "eval"):
        model.eval()
    torch.onnx.export(model, args, f, **kwargs)


def sonic_gated_mlp_in_features(module: object) -> int:
    """``SonicGatedMLP`` 或包装它的 encoder/decoder 的第一层输入维。"""
    body = getattr(module, "body", module)
    if hasattr(body, "in_features"):
        return int(body.in_features)
    hidden = getattr(body, "hidden", None)
    if hidden is not None and len(hidden) > 0:
        return int(hidden[0].in_features)
    raise AttributeError(f"Cannot resolve Sonic MLP input dim on {type(module).__name__}")


def sonic_gated_mlp_out_features(module: object) -> int:
    """``SonicGatedMLP`` 输出头 out_features（motion ref decoder 等）。"""
    body = getattr(module, "body", module)
    out = getattr(body, "out", None)
    if out is not None:
        return int(out.out_features)
    raise AttributeError(f"Cannot resolve Sonic MLP output dim on {type(module).__name__}")


def sonic_state_dict_mlp_in_features(state_dict: dict[str, torch.Tensor], prefix: str) -> int:
    """从 checkpoint 权重推断 Sonic MLP 第一层输入维（兼容 ``body.hidden.0`` 与旧 ``fc1``）。"""
    new_key = f"{prefix}.body.hidden.0.weight"
    old_key = f"{prefix}.fc1.weight"
    if new_key in state_dict:
        return int(state_dict[new_key].shape[1])
    if old_key in state_dict:
        return int(state_dict[old_key].shape[1])
    raise KeyError(
        f"checkpoint 中未找到 {prefix} 的首层权重（期望 {new_key!r} 或 {old_key!r}）。"
    )


def sonic_state_dict_actor_num_actions(state_dict: dict[str, torch.Tensor], prefix: str = "actor") -> int:
    """从 checkpoint 权重推断动作维（兼容 ``body.out`` 与旧 ``fc_out``）。"""
    new_key = f"{prefix}.body.out.weight"
    old_key = f"{prefix}.fc_out.weight"
    if new_key in state_dict:
        return int(state_dict[new_key].shape[0])
    if old_key in state_dict:
        return int(state_dict[old_key].shape[0])
    raise KeyError(
        f"checkpoint 中未找到 {prefix} 的输出层权重（期望 {new_key!r} 或 {old_key!r}）。"
    )


def sonic_state_dict_has_robot_encoder(state_dict: dict[str, torch.Tensor]) -> bool:
    """checkpoint 是否含 Sonic robot_encoder 权重。"""
    return (
        "robot_encoder.body.hidden.0.weight" in state_dict
        or "robot_encoder.fc1.weight" in state_dict
    )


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
            export_onnx(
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
            export_onnx(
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
    return current + hist_out + tok


def _assert_sonic_policy_obs_matches_weights(policy: object) -> None:
    """Sonic 策略：标称 obs 切分须与网络权重一致，否则导出的 ONNX 输入维会错。

    期望展平 policy 输入维度 = ``proprio_history_dim + cmd_window_flat_dim``，
    且 robot encoder 第一层 in_features == cmd_window_flat_dim，
    actor 第一层 in_features 与 ``policy_in_dim`` 一致：
    ``flatten`` 时为 ``proprio_history_dim + token_out_dim``；
    ``cnn`` 时为 ``proprio_dim + history_out_dim + token_out_dim``（含当前帧拼接）。
    """
    enc_in = sonic_gated_mlp_in_features(policy.robot_encoder)
    cfg_cmd = int(policy.cmd_window_flat_dim)
    if enc_in != cfg_cmd:
        raise ValueError(
            f"Sonic export: cmd_window_flat_dim ({cfg_cmd}) != robot_encoder input ({enc_in}). "
            "Policy config 与 checkpoint 权重不一致，请勿导出。"
        )
    act_in = sonic_gated_mlp_in_features(policy.actor)
    exp_in = _sonic_expected_policy_in_dim(policy)
    if act_in != exp_in:
        raise ValueError(
            f"Sonic export: actor input ({act_in}) != expected policy_in_dim ({exp_in}). "
            "Policy 内部维度（本体历史 flatten/cnn、token）与权重不一致，请勿导出。"
        )


class _OnnxSonicCommandEncoderExport(torch.nn.Module):
    """ONNX：``cmd_flat`` → FSQ token（与 ``SonicRobotMotionActorCritic.encode_robot_motion_token`` 一致）。"""

    def __init__(self, robot_encoder: torch.nn.Module):
        super().__init__()
        self.robot_encoder = robot_encoder

    def forward(self, cmd_flat: torch.Tensor) -> torch.Tensor:
        return self.robot_encoder(cmd_flat)


class _OnnxSonicMotionRefDecoderExport(torch.nn.Module):
    """ONNX：``motion_token`` → 重建 command 窗（与 ``decode_robot_motion_command`` / L_recon 的 𝒟_r 一致）。"""

    def __init__(self, motion_ref_decoder: torch.nn.Module):
        super().__init__()
        self.motion_ref_decoder = motion_ref_decoder

    def forward(self, motion_token: torch.Tensor) -> torch.Tensor:
        return self.motion_ref_decoder(motion_token)


class _OnnxSonicDecoderExport(torch.nn.Module):
    """ONNX：本体历史分支 + ``SonicControlDecoder`` 一段图。

    输入 ``motion_token`` 须与独立导出的 ``_OnnxSonicCommandEncoderExport`` 输出一致；
    拼接顺序与 ``SonicRobotMotionActorCritic._encode_with_token`` 相同：
    ``concat(proprio_feat, motion_token)`` → ``actor``。
    """

    def __init__(
        self,
        actor: torch.nn.Module,
        history_encoder: torch.nn.Module | None,
        include_proprio_current: bool,
        proprio_dim: int,
        history_length: int,
    ):
        super().__init__()
        self.actor = actor
        self.history_encoder = history_encoder
        self.include_proprio_current = include_proprio_current
        self.proprio_dim = proprio_dim
        self.history_length = history_length

    def _proprio_feat(self, proprio_flat: torch.Tensor) -> torch.Tensor:
        if self.history_encoder is None:
            return proprio_flat
        proprio_history = proprio_flat.view(-1, self.history_length, self.proprio_dim)
        history_feat = self.history_encoder(proprio_history)
        parts: list[torch.Tensor] = []
        if self.include_proprio_current:
            parts.append(proprio_history[:, -1, :])
        parts.append(history_feat)
        return torch.cat(parts, dim=-1)

    def forward(self, proprio_flat: torch.Tensor, motion_token: torch.Tensor) -> torch.Tensor:
        p = self._proprio_feat(proprio_flat)
        return self.actor(torch.cat([p, motion_token], dim=-1))


class _OnnxPolicyExporterSonic(torch.nn.Module):
    """Export ``SonicRobotMotionActorCritic`` 确定性动作头：与 ``act_inference`` 一致。

    ``obs`` → 切分本体历史与命令窗 →（可选 CNN 历史编码 + 当前帧）→ ``robot_encoder``（含 FSQ）→ 拼接 token
    → ``SonicControlDecoder``。不包含 critic / 采样噪声，导出为动作均值，供部署推理。

    ONNX 输入 ``obs`` 形状为 ``[batch, proprio_history_dim + cmd_window_flat_dim]``，
    与训练时 policy 组观测展平长度一致；``history_encoder_type=='cnn'`` 时本体历史在图内经 CNN 压缩后再进 MLP。
    """

    def __init__(self, policy, normalizer=None, verbose=False):
        super().__init__()
        self.verbose = verbose
        _assert_sonic_policy_obs_matches_weights(policy)
        # 清除训练前向缓存的非叶张量，避免 deepcopy 报错（同 Transformer MoE 导出路径）
        if hasattr(policy, "clear_runtime_caches"):
            policy.clear_runtime_caches()
        elif hasattr(policy, "robot_encoder") and hasattr(policy.robot_encoder, "clear_runtime_caches"):
            policy.robot_encoder.clear_runtime_caches()
            policy._last_pre_quant_tanh = None
            policy._last_motion_token = None
        self.robot_encoder = copy.deepcopy(policy.robot_encoder)
        self.actor = copy.deepcopy(policy.actor)
        motion_ref_dec = getattr(policy, "motion_ref_decoder", None)
        self.motion_ref_decoder = (
            copy.deepcopy(motion_ref_dec) if motion_ref_dec is not None else None
        )
        hist_enc = getattr(policy, "history_encoder", None)
        self.history_encoder = copy.deepcopy(hist_enc) if hist_enc is not None else None
        self.include_proprio_current = bool(getattr(policy, "include_proprio_current", False))
        self.proprio_dim = policy.proprio_dim
        self.history_length = policy.history_length
        self.cmd_per_frame_dim = policy.cmd_per_frame_dim
        self.cmd_window_len = policy.cmd_window_len
        self.proprio_history_dim = policy.proprio_history_dim
        self.cmd_window_flat_dim = policy.cmd_window_flat_dim
        self.history_out_dim = int(getattr(policy, "history_out_dim", policy.proprio_history_dim))
        self.token_out_dim = int(policy.token_out_dim)
        if normalizer:
            self.normalizer = copy.deepcopy(normalizer)
        else:
            self.normalizer = torch.nn.Identity()

    def _split_obs(self, observations: torch.Tensor):
        idx = 0
        proprio_flat = observations[:, idx : idx + self.proprio_history_dim]
        idx += self.proprio_history_dim
        cmd_flat = observations[:, idx : idx + self.cmd_window_flat_dim]
        return proprio_flat, cmd_flat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.normalizer(x)
        proprio_flat, cmd_flat = self._split_obs(x)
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
        actor_input = torch.cat(parts, dim=-1)
        return self.actor(actor_input)

    def export(self, path, filename):
        os.makedirs(path, exist_ok=True)
        self.to("cpu")
        # 与 __init__ 中校验一致；显式用 encoder 第一层输入维作为 cmd 展平长度（= cmd_window_flat_dim）
        input_features = self.proprio_history_dim + sonic_gated_mlp_in_features(self.robot_encoder)
        if self.verbose:
            cmd_in = sonic_gated_mlp_in_features(self.robot_encoder)
            print(
                f"[Sonic ONNX] obs dim={input_features} "
                f"(proprio_hist={self.proprio_history_dim}, cmd_flat={cmd_in})"
            )
        obs = torch.zeros(1, input_features)
        export_onnx(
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

    def proprio_feat_dim(self) -> int:
        """与 ``forward`` 中拼入 ``actor`` 之前的 proprio 段总维一致（不含 token）。"""
        if self.history_encoder is None:
            return self.proprio_history_dim
        current = self.proprio_dim if self.include_proprio_current else 0
        return current + self.history_out_dim

    def export_command_encoder_onnx(self, path: str, filename: str = "policy_cmd_encoder.onnx") -> None:
        """导出命令编码器：输入 ``cmd_flat`` ``[B, cmd_window_flat_dim]``，输出 token ``[B, token_out_dim]``。"""
        os.makedirs(path, exist_ok=True)
        self.to("cpu")
        m = _OnnxSonicCommandEncoderExport(self.robot_encoder).eval()
        cmd_dim = sonic_gated_mlp_in_features(self.robot_encoder)
        dummy = torch.zeros(1, cmd_dim)
        if self.verbose:
            print(f"[Sonic ONNX segment] cmd_encoder: in={cmd_dim}, out={self.token_out_dim} -> {filename}")
        export_onnx(
            m,
            dummy,
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["cmd_flat"],
            output_names=["motion_token"],
            dynamic_axes={},
        )

    def export_proprio_and_decoder_onnx(
        self, path: str, filename: str = "policy_proprio_decoder.onnx"
    ) -> None:
        """导出本体分支 + 控制解码器 ONNX：输入 ``proprio_flat``, ``motion_token``；输出 ``actions``。"""
        os.makedirs(path, exist_ok=True)
        self.to("cpu")
        m = _OnnxSonicDecoderExport(
            self.actor,
            self.history_encoder,
            self.include_proprio_current,
            self.proprio_dim,
            self.history_length,
        ).eval()
        dummy_p = torch.zeros(1, self.proprio_history_dim)
        dummy_z = torch.zeros(1, self.token_out_dim)
        if self.verbose:
            print(
                f"[Sonic ONNX segment] proprio+decoder: proprio_in={self.proprio_history_dim}, "
                f"token_in={self.token_out_dim}, actor_in={sonic_gated_mlp_in_features(self.actor)} -> {filename}"
            )
        export_onnx(
            m,
            (dummy_p, dummy_z),
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["proprio_flat", "motion_token"],
            output_names=["actions"],
            dynamic_axes={},
        )

    def export_motion_ref_decoder_onnx(
        self, path: str, filename: str = "policy_motion_ref_decoder.onnx"
    ) -> None:
        """导出运动参考解码器 𝒟_r：输入 ``motion_token``，输出重建 ``cmd_flat``（推理可视化 / 去噪检查）。"""
        if self.motion_ref_decoder is None:
            if self.verbose:
                print("[Sonic ONNX segment] motion_ref_decoder disabled, skip export")
            return
        os.makedirs(path, exist_ok=True)
        self.to("cpu")
        m = _OnnxSonicMotionRefDecoderExport(self.motion_ref_decoder).eval()
        dummy_z = torch.zeros(1, self.token_out_dim)
        cmd_out_dim = sonic_gated_mlp_out_features(self.motion_ref_decoder)
        if self.verbose:
            print(
                f"[Sonic ONNX segment] motion_ref_decoder: token_in={self.token_out_dim}, "
                f"cmd_out={cmd_out_dim} -> {filename}"
            )
        export_onnx(
            m,
            dummy_z,
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["motion_token"],
            output_names=["cmd_recon"],
            dynamic_axes={},
        )

    def export_segmented_onnx(
        self,
        path: str,
        cmd_encoder_filename: str = "policy_cmd_encoder.onnx",
        proprio_decoder_filename: str = "policy_proprio_decoder.onnx",
        motion_ref_decoder_filename: str = "policy_motion_ref_decoder.onnx",
    ) -> None:
        """写出 Sonic 分段 ONNX：命令编码器、（可选）运动参考解码器、本体+控制解码器。

        部署：``normalizer(obs)`` 后切片，再 ``z = cmd_encoder(cmd_flat)``，
        ``cmd_recon = motion_ref_decoder(z)``（可视化），
        ``actions = proprio_decoder(proprio_flat, z)``。
        """
        self.export_command_encoder_onnx(path, cmd_encoder_filename)
        # self.export_motion_ref_decoder_onnx(path, motion_ref_decoder_filename)
        self.export_proprio_and_decoder_onnx(path, proprio_decoder_filename)


def export_sonic_policy_onnx_segments(
    policy: object,
    path: str,
    normalizer: object | None = None,
    verbose: bool = False,
    *,
    cmd_encoder_filename: str = "policy_cmd_encoder.onnx",
    proprio_decoder_filename: str = "policy_proprio_decoder.onnx",
    motion_ref_decoder_filename: str = "policy_motion_ref_decoder.onnx",
) -> None:
    """将 ``SonicRobotMotionActorCritic`` 拆成 ONNX 子图（命令编码 / 可选 𝒟_r 重建 / 本体+控制解码）。

    见 ``_OnnxPolicyExporterSonic.export_segmented_onnx``。``normalizer`` 不写入子图，
    部署端须对完整观测先做与训练相同的归一化再切片。
    """
    if not hasattr(policy, "robot_encoder"):
        raise TypeError("export_sonic_policy_onnx_segments 仅支持带 robot_encoder 的 Sonic 策略（SonicRobotMotionActorCritic）。")
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    exporter = _OnnxPolicyExporterSonic(policy, normalizer, verbose)
    exporter.export_segmented_onnx(
        path,
        cmd_encoder_filename=cmd_encoder_filename,
        proprio_decoder_filename=proprio_decoder_filename,
        motion_ref_decoder_filename=motion_ref_decoder_filename,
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
        export_onnx(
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
        export_onnx(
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
        
        export_onnx(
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
        export_onnx(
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
