from __future__ import annotations

import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING, field
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionLoader:
    def __init__(self, motion_file: str, body_indexes: Sequence[int], device: str = "cpu"):
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file)
        self.fps = data["fps"]
        self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
        self._body_quat_w = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(data["body_lin_vel_w"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(data["body_ang_vel_w"], dtype=torch.float32, device=device)
        self._body_indexes = body_indexes
        self.time_step_total = self.joint_pos.shape[0]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        motion_files: list[str] = []

        def _expand_path(p: str):
            path = Path(p)
            if path.is_dir():
                # 读取文件夹内所有文件，按名称排序
                for f in sorted(path.iterdir()):
                    if f.is_file():
                        motion_files.append(str(f))
            elif path.is_file():
                motion_files.append(str(path))
            else:
                raise FileNotFoundError(f"motion_file not found: {p}")

        if self.cfg.motion_file:
            _expand_path(self.cfg.motion_file)
        # if self.cfg.motion_files:
        #     for p in self.cfg.motion_files:
        #         _expand_path(p)

        assert len(motion_files) > 0, "必须提供至少一个 motion_file 或 motion_files"

        self.motion_loaders = [
            MotionLoader(motion_file=mf, body_indexes=self.body_indexes, device=self.device) for mf in motion_files
        ]
        self.num_motions = len(self.motion_loaders)
        self.motion_lengths = torch.tensor(
            [m.time_step_total for m in self.motion_loaders], device=self.device, dtype=torch.long
        )
        self.motion_offsets = torch.zeros(self.num_motions + 1, device=self.device, dtype=torch.long)
        self.motion_offsets[1:] = torch.cumsum(self.motion_lengths, dim=0)
        # 预先堆叠所有 motion 张量，后续通过 offset+index 一次性 gather，避免循环
        self.motion_tensors = {
            attr: torch.cat([getattr(m, attr) for m in self.motion_loaders], dim=0)
            for attr in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            )
        }
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.motion_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        self.bin_counts = [
            int(motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
            for motion in self.motion_loaders
        ]
        self.bin_failed_counts = [
            torch.zeros(bin_count, dtype=torch.float, device=self.device) for bin_count in self.bin_counts
        ]
        self._current_bin_failed_list = [
            torch.zeros(bin_count, dtype=torch.float, device=self.device) for bin_count in self.bin_counts
        ]
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

        # 初始为每个环境随机分配一个运动序列
        self._assign_motion(torch.arange(self.num_envs, device=self.device, dtype=torch.long))

        # 每个运动序列的学习质量统计（滑动平均）
        motion_metric_keys = (
            "error_anchor_pos",
            "error_anchor_rot",
            "error_body_pos",
            "error_body_rot",
            "error_joint_pos",
            "error_joint_vel",
        )
        self.motion_stats = {
            k: torch.zeros(self.num_motions, device=self.device, dtype=torch.float32) for k in motion_metric_keys
        }
        self._motion_metrics_step = 0
        self.motion_files = motion_files  # 记录文件名用于日志

    @property
    def command(self) -> torch.Tensor:  # TODO Consider again if this is the best observation
        return torch.cat([self.joint_pos, self.joint_vel], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._gather_motion_tensor("joint_pos")

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._gather_motion_tensor("joint_vel")

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_pos_w") + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_quat_w")

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_lin_vel_w")

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._gather_motion_tensor("body_ang_vel_w")

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, self.motion_anchor_body_index]

    def _gather_motion_tensor(self, attr: str) -> torch.Tensor:
        """基于预堆叠张量 + offset 一次 gather，避免循环。"""
        lengths = self.motion_lengths[self.motion_indices]
        t = torch.minimum(self.time_steps, lengths - 1)  # 保护边界
        idx = self.motion_offsets[self.motion_indices] + t
        return self.motion_tensors[attr][idx]

    def _assign_motion(self, env_ids: torch.Tensor):
        """为指定环境随机选择一个运动序列并重置时间步。"""
        if len(env_ids) == 0:
            return
        rand_idx = torch.randint(len(self.motion_loaders), (len(env_ids),), device=self.device)
        self.motion_indices[env_ids] = rand_idx
        self.time_steps[env_ids] = 0

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_default_pos(self) -> torch.Tensor:
        return self.robot.data.default_joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w[:, self.robot_anchor_body_index]

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

        self._update_motion_stats()

    def _update_motion_stats(self):
        """按序列汇总关键误差并做滑动平均，向量化实现避免 Python 循环。"""
        self._motion_metrics_step += 1
        alpha = self.cfg.motion_metrics_alpha
        unique_ids = torch.unique(self.motion_indices)
        for motion_idx in unique_ids:
            mask = self.motion_indices == motion_idx
            if not torch.any(mask):
                continue
            for k, buf in self.motion_stats.items():
                val = self.metrics[k][mask].mean()
                self.motion_stats[k][motion_idx] = alpha * val + (1 - alpha) * buf[motion_idx]

        # 可选打印
        if (
            self.cfg.motion_metrics_log_interval > 0
            and self._motion_metrics_step % self.cfg.motion_metrics_log_interval == 0
        ):
            header = f"[MotionStats @ step {self._motion_metrics_step}]"
            print(header)
            for i, fname in enumerate(self.motion_files):
                line_parts = [f"  {Path(fname).name}"]
                for k, v in self.motion_stats.items():
                    line_parts.append(f"{k}={v[i].item():.5f}")
                print(" ".join(line_parts))

    def get_motion_stats(self) -> dict[str, torch.Tensor]:
        """返回每个运动序列的滑动平均指标（在 device 上，可自行 .cpu() 打印/记录）。"""
        return {k: v.clone() for k, v in self.motion_stats.items()}

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return

        env_ids = torch.tensor(list(env_ids), device=self.device, dtype=torch.long)
        motion_idxs = self.motion_indices[env_ids]
        unique_motion, inverse = torch.unique(motion_idxs, return_inverse=True)

        for u_idx, motion_idx in enumerate(unique_motion):
            mask = inverse == u_idx
            selected_envs = env_ids[mask]
            if len(selected_envs) == 0:
                continue

            bin_count = self.bin_counts[int(motion_idx)]
            bin_failed_count = self.bin_failed_counts[int(motion_idx)]
            current_bin_failed = self._current_bin_failed_list[int(motion_idx)]
            motion_length = self.motion_lengths[int(motion_idx)]

            episode_failed = self._env.termination_manager.terminated[selected_envs]
            if torch.any(episode_failed):
                time_steps_sel = self.time_steps[selected_envs]
                current_bin_index = torch.clamp(
                    (time_steps_sel * bin_count) // max(motion_length, 1), 0, bin_count - 1
                )
                fail_bins = current_bin_index[episode_failed]
                # 更新 current_bin_failed（使用 bincount，避免显式循环）
                current_bin_failed.zero_()
                current_bin_failed[: bin_count] = torch.bincount(fail_bins, minlength=bin_count)

            # sampling probabilities（conv1d 保持原逻辑）
            sampling_probabilities = bin_failed_count + self.cfg.adaptive_uniform_ratio / float(bin_count)
            sampling_probabilities = torch.nn.functional.pad(
                sampling_probabilities.unsqueeze(0).unsqueeze(0),
                (0, self.cfg.adaptive_kernel_size - 1),
                mode="replicate",
            )
            sampling_probabilities = torch.nn.functional.conv1d(
                sampling_probabilities, self.kernel.view(1, 1, -1)
            ).view(-1)
            sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

            sampled_bins = torch.multinomial(sampling_probabilities, len(selected_envs), replacement=True)
            new_steps = (sampled_bins / bin_count * (motion_length - 1)).long()
            self.time_steps[selected_envs] = new_steps

            H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
            H_norm = H / math.log(bin_count)
            pmax, imax = sampling_probabilities.max(dim=0)
            self.metrics["sampling_entropy"][selected_envs] = H_norm
            self.metrics["sampling_top1_prob"][selected_envs] = pmax
            self.metrics["sampling_top1_bin"][selected_envs] = imax.float() / bin_count

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.tensor(list(env_ids), device=self.device, dtype=torch.long)
        self._assign_motion(env_ids)
        self._adaptive_sampling(env_ids)

         # Determine which environments should use initial state sampling

        use_initial_state = torch.rand(len(env_ids), device=self.device) < self.cfg.initial_state_sampling_prob

        initial_state_env_ids = torch.tensor([env_ids[i] for i in range(len(env_ids)) if use_initial_state[i]], 
                                           device=self.device, dtype=torch.long)

        normal_env_ids = torch.tensor([env_ids[i] for i in range(len(env_ids)) if not use_initial_state[i]], 
                                    device=self.device, dtype=torch.long)



        # Set time_steps to 0 for environments using initial state sampling

        if len(initial_state_env_ids) > 0:

            self.time_steps[initial_state_env_ids] = 0



        # Process normal environments with motion randomization

        if len(normal_env_ids) > 0:

            self._resample_normal_command(normal_env_ids)

        

        # Process initial state environments

        if len(initial_state_env_ids) > 0:

            self._resample_initial_state_command(initial_state_env_ids)



    def _resample_normal_command(self, env_ids: torch.Tensor):

        """Resample command with motion randomization for normal environments."""

        root_pos = self.body_pos_w[:, 0].clone()
        root_ori = self.body_quat_w[:, 0].clone()
        root_lin_vel = self.body_lin_vel_w[:, 0].clone()
        root_ang_vel = self.body_ang_vel_w[:, 0].clone()

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos[env_ids] += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori[env_ids] = quat_mul(orientations_delta, root_ori[env_ids])
        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        ranges = torch.tensor(range_list, device=self.device)
        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel[env_ids] += rand_samples[:, :3]
        root_ang_vel[env_ids] += rand_samples[:, 3:]

        joint_pos = self.joint_pos.clone()
        joint_vel = self.joint_vel.clone()

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )
        self.robot.write_joint_state_to_sim(joint_pos[env_ids], joint_vel[env_ids], env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )
    def _resample_initial_state_command(self, env_ids: torch.Tensor):

        """Resample command from robot's initial state with noise."""

        # Start from robot's default initial state (from mirax3.py init_state)

        root_pos = torch.zeros((len(env_ids), 3), device=self.device)

        root_pos[:, 2] = 0.78  # Default height from mirax3.py

        

        root_ori = torch.zeros((len(env_ids), 4), device=self.device)

        root_ori[:, 0] = 1.0  # Identity quaternion [w, x, y, z]

        

        root_lin_vel = torch.zeros((len(env_ids), 3), device=self.device)

        root_ang_vel = torch.zeros((len(env_ids), 3), device=self.device)



        # Use robot's default joint positions from initial state

        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()

        joint_vel = torch.zeros_like(joint_pos)



        # Add noise to the initial state

        # Apply pose randomization

        range_list = [self.cfg.pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]

        ranges = torch.tensor(range_list, device=self.device)

        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)

        root_pos += rand_samples[:, 0:3]

        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])

        root_ori = quat_mul(orientations_delta, root_ori)

        

        # Apply velocity randomization

        range_list = [self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]

        ranges = torch.tensor(range_list, device=self.device)

        rand_samples = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)

        root_lin_vel += rand_samples[:, :3]

        root_ang_vel += rand_samples[:, 3:]



        # Apply joint position randomization

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)

        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits[env_ids]

        joint_pos = torch.clip(

            joint_pos, soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]

        )



        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self.robot.write_root_state_to_sim(

            torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1),

            env_ids=env_ids,

        )


    def _update_command(self):
        self.time_steps += 1
        motion_lengths = self.motion_lengths[self.motion_indices]
        env_ids = torch.where(self.time_steps >= motion_lengths)[0]
        self._resample_command(env_ids)

        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        for i, (bin_failed, current_failed) in enumerate(
            zip(self.bin_failed_counts, self._current_bin_failed_list, strict=False)
        ):
            self.bin_failed_counts[i] = (
                self.cfg.adaptive_alpha * current_failed + (1 - self.cfg.adaptive_alpha) * bin_failed
            )
            current_failed.zero_()

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING

    motion_file: str | None = None
    motion_files: list[str] = field(default_factory=list)
    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)

    adaptive_kernel_size: int = 3
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    # 初始状态采样比例
    initial_state_sampling_prob: float = 0.1  # Probability to sample from initial state

    # 每个运动序列统计的滑动平均系数（0-1，越大越跟踪近期）
    motion_metrics_alpha: float = 0.05

    # 多少次 _update_metrics 打印一次 motion stats（<=0 表示不打印）
    motion_metrics_log_interval: int = 1000

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
