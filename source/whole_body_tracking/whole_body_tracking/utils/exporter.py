# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import onnx
import torch

from isaaclab_rl.rsl_rl.exporter import _OnnxPolicyExporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from whole_body_tracking.rsl_rl.exporter import (
    _OnnxPolicyExporterSonic,
    _OnnxPolicyExporterTransformer,
    _OnnxPolicyExporterTransformer1,
    export_onnx,
    sonic_gated_mlp_in_features,
)
from whole_body_tracking.tasks.tracking.mdp import MotionCommand

def list_to_csv_str(arr, *, decimals: int = 3, delimiter: str = ",") -> str:
    fmt = f"{{:.{decimals}f}}"
    return delimiter.join(
        fmt.format(x) if isinstance(x, (int, float)) else str(x) for x in arr  # numbers → format, strings → as-is
    )


def attach_onnx_metadata(env: ManagerBasedRLEnv, run_path: str, path: str, filename="policy.onnx") -> None:
    onnx_path = os.path.join(path, filename)
    metadata = {
        "run_path": run_path,
        "joint_names": env.scene["robot"].data.joint_names,
        "joint_stiffness": env.scene["robot"].data.default_joint_stiffness.torch[0].cpu().tolist(),
        "joint_damping": env.scene["robot"].data.default_joint_damping.torch[0].cpu().tolist(),
        "default_joint_pos": env.scene["robot"].data.default_joint_pos_nominal.cpu().tolist(),
        "command_names": env.command_manager.active_terms,
        "observation_names": env.observation_manager.active_terms["policy"],
        "action_scale": env.action_manager.get_term("joint_pos")._scale[0].cpu().tolist(),
        "anchor_body_name": env.command_manager.get_term("motion").cfg.anchor_body_name,
        "body_names": env.command_manager.get_term("motion").cfg.body_names,
    }

    model = onnx.load(onnx_path)

    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
        model.metadata_props.append(entry)

    onnx.save(model, onnx_path)


def export_motion_policy_as_onnx(
    env: ManagerBasedRLEnv,
    actor_critic: object,
    path: str,
    normalizer: object | None = None,
    filename="policy.onnx",
    verbose=False,
):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    if hasattr(actor_critic, "encoder_layers") and hasattr(actor_critic, "future_command_mlp"):
        policy_exporter = _OnnxMotionPolicyExporterTransformer1(env, actor_critic, normalizer, verbose)
    elif hasattr(actor_critic, "history_encoder") and hasattr(actor_critic, "command_encoder"):
        policy_exporter = _OnnxMotionPolicyExporterTransformer(env, actor_critic, normalizer, verbose)
    elif hasattr(actor_critic, "robot_encoder"):
        policy_exporter = _OnnxMotionPolicyExporterSonic(env, actor_critic, normalizer, verbose)
        policy_exporter.export_segmented_onnx(
            path,
            "gmt_encoder.onnx",
            "gmt_decoder.onnx",
            motion_ref_decoder_filename="gmt_motion_ref_decoder.onnx",
        )
        attach_onnx_metadata(env, "none", path, "gmt_decoder.onnx")
    else:
        policy_exporter = _OnnxMotionPolicyExporter(env, actor_critic, normalizer, verbose)
    policy_exporter.export(path, filename)


class _OnnxMotionPolicyExporter(_OnnxPolicyExporter):
    def __init__(self, env: ManagerBasedRLEnv, actor_critic, normalizer=None, verbose=False):
        super().__init__(actor_critic, normalizer, verbose)
        cmd: MotionCommand = env.command_manager.get_term("motion")

        # 导出时仅使用第一个运动序列
        motion0 = cmd.motion_loaders[0]
        self.joint_pos = motion0.joint_pos.to("cpu")
        self.joint_vel = motion0.joint_vel.to("cpu")
        self.body_pos_w = motion0.body_pos_w.to("cpu")
        self.body_quat_w = motion0.body_quat_w.to("cpu")
        self.body_lin_vel_w = motion0.body_lin_vel_w.to("cpu")
        self.body_ang_vel_w = motion0.body_ang_vel_w.to("cpu")
        self.time_step_total = self.joint_pos.shape[0]

    def forward(self, x, time_step):
        time_step_clamped = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        return (
            self.actor(self.normalizer(x)),
            self.joint_pos[time_step_clamped],
            self.joint_vel[time_step_clamped],
            self.body_pos_w[time_step_clamped],
            self.body_quat_w[time_step_clamped],
            self.body_lin_vel_w[time_step_clamped],
            self.body_ang_vel_w[time_step_clamped],
        )

    def export(self, path, filename):
        self.to("cpu")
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
        time_step = torch.zeros(1, 1)
        export_onnx(
            self,
            (obs, time_step),
            os.path.join(path, filename),
            export_params=True,
            opset_version=11,
            verbose=self.verbose,
            input_names=["obs", "time_step"],
            output_names=[
                "actions",
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ],
            dynamic_axes={},
        )


class _OnnxMotionPolicyExporterSonic(_OnnxPolicyExporterSonic):
    """Sonic 策略 ONNX：与训练 ``act_inference`` 一致，并附带与 Transformer 导出相同的 motion 输出。"""

    def __init__(self, env: ManagerBasedRLEnv, actor_critic, normalizer=None, verbose=False):
        super().__init__(actor_critic, normalizer, verbose)
        cmd: MotionCommand = env.command_manager.get_term("motion")

        motion0 = cmd.motion_loaders[0]
        self.joint_pos = motion0.joint_pos.to("cpu")
        self.joint_vel = motion0.joint_vel.to("cpu")
        self.body_pos_w = motion0.body_pos_w.to("cpu")
        self.body_quat_w = motion0.body_quat_w.to("cpu")
        self.body_lin_vel_w = motion0.body_lin_vel_w.to("cpu")
        self.body_ang_vel_w = motion0.body_ang_vel_w.to("cpu")
        self.time_step_total = self.joint_pos.shape[0]

    def forward(self, x, time_step):
        time_step_clamped = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        actions = super().forward(x)
        return (
            actions,
            self.joint_pos[time_step_clamped],
            self.joint_vel[time_step_clamped],
            self.body_pos_w[time_step_clamped],
            self.body_quat_w[time_step_clamped],
            self.body_lin_vel_w[time_step_clamped],
            self.body_ang_vel_w[time_step_clamped],
        )

    def export(self, path, filename):
        self.to("cpu")
        # 与 rsl_rl.exporter._OnnxPolicyExporterSonic 一致：cmd 展平维以 encoder 第一层为准（已在校验中与 cfg 对齐）
        input_features = self.proprio_history_dim + sonic_gated_mlp_in_features(self.robot_encoder)
        if self.verbose:
            cmd_in = sonic_gated_mlp_in_features(self.robot_encoder)
            print(
                f"[Sonic motion ONNX] obs dim={input_features} "
                f"(proprio_hist={self.proprio_history_dim}, cmd_flat={cmd_in})"
            )
        obs = torch.zeros(1, input_features)
        time_step = torch.zeros(1, 1)
        export_onnx(
            self,
            (obs, time_step),
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs", "time_step"],
            output_names=[
                "actions",
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ],
            dynamic_axes={},
        )


class _OnnxMotionPolicyExporterTransformer(_OnnxPolicyExporterTransformer):
    """Exporter of Transformer-based motion policy into ONNX file with motion data."""

    def __init__(self, env: ManagerBasedRLEnv, actor_critic, normalizer=None, verbose=False):
        super().__init__(actor_critic, normalizer, verbose)
        cmd: MotionCommand = env.command_manager.get_term("motion")

        # 导出时仅使用第一个运动序列
        motion0 = cmd.motion_loaders[0]
        self.joint_pos = motion0.joint_pos.to("cpu")
        self.joint_vel = motion0.joint_vel.to("cpu")
        self.body_pos_w = motion0.body_pos_w.to("cpu")
        self.body_quat_w = motion0.body_quat_w.to("cpu")
        self.body_lin_vel_w = motion0.body_lin_vel_w.to("cpu")
        self.body_ang_vel_w = motion0.body_ang_vel_w.to("cpu")
        self.time_step_total = self.joint_pos.shape[0]

    def forward(self, x, time_step):
        """前向推理：normalize → split → encode → actor，并返回 motion 数据"""
        time_step_clamped = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        # 调用父类的 forward 方法获取动作
        actions = super().forward(x)
        return (
            actions,
            self.joint_pos[time_step_clamped],
            self.joint_vel[time_step_clamped],
            self.body_pos_w[time_step_clamped],
            self.body_quat_w[time_step_clamped],
            self.body_lin_vel_w[time_step_clamped],
            self.body_ang_vel_w[time_step_clamped],
        )

    def export(self, path, filename):
        self.to("cpu")
        # 使用父类计算的输入维度
        input_features = self.proprio_history_dim + self.cmd_window_flat_dim + self.other_obs_dim
        obs = torch.zeros(1, input_features)
        time_step = torch.zeros(1, 1)
        export_onnx(
            self,
            (obs, time_step),
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs", "time_step"],
            output_names=[
                "actions",
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ],
            dynamic_axes={},
        )


class _OnnxMotionPolicyExporterTransformer1(_OnnxPolicyExporterTransformer1):
    """Exporter of Transformer1ActorCritic-based motion policy into ONNX file with motion data."""

    def __init__(self, env: ManagerBasedRLEnv, actor_critic, normalizer=None, verbose=False):
        super().__init__(actor_critic, normalizer, verbose)
        cmd: MotionCommand = env.command_manager.get_term("motion")

        motion0 = cmd.motion_loaders[0]
        self.joint_pos = motion0.joint_pos.to("cpu")
        self.joint_vel = motion0.joint_vel.to("cpu")
        self.body_pos_w = motion0.body_pos_w.to("cpu")
        self.body_quat_w = motion0.body_quat_w.to("cpu")
        self.body_lin_vel_w = motion0.body_lin_vel_w.to("cpu")
        self.body_ang_vel_w = motion0.body_ang_vel_w.to("cpu")
        self.time_step_total = self.joint_pos.shape[0]

    def forward(self, x, time_step):
        time_step_clamped = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        actions = super().forward(x)
        return (
            actions,
            self.joint_pos[time_step_clamped],
            self.joint_vel[time_step_clamped],
            self.body_pos_w[time_step_clamped],
            self.body_quat_w[time_step_clamped],
            self.body_lin_vel_w[time_step_clamped],
            self.body_ang_vel_w[time_step_clamped],
        )

    def export(self, path, filename):
        self.to("cpu")
        input_features = self.proprio_history_dim + self.cmd_window_flat_dim + self.other_obs_dim
        obs = torch.zeros(1, input_features)
        time_step = torch.zeros(1, 1)
        export_onnx(
            self,
            (obs, time_step),
            os.path.join(path, filename),
            export_params=True,
            opset_version=14,
            verbose=self.verbose,
            input_names=["obs", "time_step"],
            output_names=[
                "actions",
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ],
            dynamic_axes={},
        )



