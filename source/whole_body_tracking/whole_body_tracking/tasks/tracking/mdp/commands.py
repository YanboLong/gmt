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
                        print(f"append motion file: {f}")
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
        # 计算 episode 最大步数（timeout）
        self.max_episode_steps = int(env.max_episode_length)
        # 有效时长 = min(motion_length, timeout)，用于计算存活比例
        self.motion_effective_lengths = torch.minimum(
            self.motion_lengths, 
            torch.tensor(self.max_episode_steps, device=self.device)
        )
        # 按时长计算采样权重：时间长的运动片段采样概率更高
        self.motion_sample_weights = self.motion_lengths.float() / self.motion_lengths.sum().float()
        self.adaptive_weights = self.motion_sample_weights.clone()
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
        self.start_time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 记录起始时间步
        self.motion_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0

        # 缓存 motion 数据，避免每次属性访问都重新 gather
        num_joints = self.motion_loaders[0].joint_pos.shape[1]
        num_bodies = len(cfg.body_names)
        self._cached_joint_pos = torch.zeros(self.num_envs, num_joints, device=self.device)
        self._cached_joint_vel = torch.zeros(self.num_envs, num_joints, device=self.device)
        self._cached_body_pos_w = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        self._cached_body_quat_w = torch.zeros(self.num_envs, num_bodies, 4, device=self.device)
        self._cached_body_lin_vel_w = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        self._cached_body_ang_vel_w = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)

        self.bin_counts = torch.tensor(
            [int(motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1 for motion in self.motion_loaders],
            device=self.device,
            dtype=torch.long,
        )
        self.max_bin_count = int(self.bin_counts.max().item())
        # 2D 张量: (num_motions, max_bin_count)，多余部分为 0
        self.bin_failed_counts = torch.zeros(self.num_motions, self.max_bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.num_motions, self.max_bin_count, dtype=torch.float, device=self.device)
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

        # 每个运动序列的平均存活时间（滑动平均）- 必须在 _assign_motion 之前初始化
        self.motion_avg_survival_time = torch.zeros(self.num_motions, device=self.device, dtype=torch.float32)
        self._motion_metrics_step = 0
        self.motion_files = motion_files  # 记录文件名用于日志

        # 初始为每个环境随机分配一个运动序列
        self._assign_motion(torch.arange(self.num_envs, device=self.device, dtype=torch.long))
        # 初始化缓存
        self._refresh_motion_cache()

    @property
    def command(self) -> torch.Tensor:  # TODO Consider again if this is the best observation
        return torch.cat([self.body_lin_vel_w[:, self.motion_anchor_body_index], self.body_ang_vel_w[:, self.motion_anchor_body_index], self.joint_pos, self.joint_vel], dim=1)

    def _get_future_indices(self, num_future: int) -> torch.Tensor:
        """计算未来帧的全局索引，供多属性复用。"""
        lengths = self.motion_lengths[self.motion_indices]
        offsets = torch.arange(num_future, device=self.device) + 1
        t = torch.minimum(self.time_steps[:, None] + offsets, lengths[:, None] - 1)
        return self.motion_offsets[self.motion_indices][:, None] + t  # (num_envs, num_frames)

    def get_future_frames(self, attr: str, num_future: int = 4, indices: torch.Tensor | None = None) -> torch.Tensor:
        """获取当前帧 + 未来 num_future 帧的数据。向量化实现。
        
        Args:
            attr: motion 张量属性名
            num_future: 未来帧数量
            indices: 预计算的索引，可复用避免重复计算
        """
        if indices is None:
            indices = self._get_future_indices(num_future)
        num_frames = indices.shape[1]
        tensor = self.motion_tensors[attr]
        frames = tensor[indices.view(-1)].view(self.num_envs, num_frames, *tensor.shape[1:])
        if attr == "body_pos_w":
            frames = frames + self._env.scene.env_origins[:, None, None, :]
        return frames

    def get_future_frames_batch(self, attrs: list[str], num_future: int = 4) -> dict[str, torch.Tensor]:
        """批量获取多个属性的未来帧，共享索引计算。"""
        indices = self._get_future_indices(num_future)
        return {attr: self.get_future_frames(attr, num_future, indices) for attr in attrs}

    def _get_window_indices(self, num_past: int, num_future: int) -> torch.Tensor:
        """计算前N帧 + 当前帧 + 后N帧的全局索引。
        
        返回索引顺序：[t-num_past, ..., t-1, t, t+1, ..., t+num_future]
        
        Args:
            num_past: 过去帧数量
            num_future: 未来帧数量
            
        Returns:
            全局索引张量，形状为 (num_envs, num_past + 1 + num_future)
        """
        lengths = self.motion_lengths[self.motion_indices]
        # 过去帧偏移: [-num_past, ..., -1]，当前帧: [0]，未来帧: [1, ..., num_future]
        offsets = torch.arange(-num_past, num_future + 1, device=self.device)  # (-num_past, ..., 0, ..., num_future)
        # 计算局部时间步，clamp到[0, length-1]
        t = torch.clamp(self.time_steps[:, None] + offsets, min=0)
        t = torch.minimum(t, lengths[:, None] - 1)
        return self.motion_offsets[self.motion_indices][:, None] + t  # (num_envs, num_past + 1 + num_future)

    def get_window_frames(self, attr: str, num_past: int = 4, num_future: int = 4, indices: torch.Tensor | None = None) -> torch.Tensor:
        """获取前N帧 + 当前帧 + 后N帧的数据。
        
        Args:
            attr: motion 张量属性名
            num_past: 过去帧数量
            num_future: 未来帧数量
            indices: 预计算的索引，可复用避免重复计算
            
        Returns:
            形状为 (num_envs, num_past + 1 + num_future, *feature_shape) 的张量
        """
        if indices is None:
            indices = self._get_window_indices(num_past, num_future)
        num_frames = indices.shape[1]
        tensor = self.motion_tensors[attr]
        frames = tensor[indices.view(-1)].view(self.num_envs, num_frames, *tensor.shape[1:])
        if attr == "body_pos_w":
            frames = frames + self._env.scene.env_origins[:, None, None, :]
        return frames

    def get_window_frames_batch(self, attrs: list[str], num_past: int = 4, num_future: int = 4) -> dict[str, torch.Tensor]:
        """批量获取多个属性的窗口帧（前N + 当前 + 后N），共享索引计算。
        
        Args:
            attrs: motion 张量属性名列表
            num_past: 过去帧数量
            num_future: 未来帧数量
            
        Returns:
            字典，key为属性名，value为形状 (num_envs, num_past + 1 + num_future, *feature_shape) 的张量
        """
        indices = self._get_window_indices(num_past, num_future)
        return {attr: self.get_window_frames(attr, num_past, num_future, indices) for attr in attrs}

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._cached_joint_pos

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._cached_joint_vel

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._cached_body_pos_w

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._cached_body_quat_w

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._cached_body_lin_vel_w

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._cached_body_ang_vel_w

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

    def _refresh_motion_cache(self):
        """刷新 motion 数据缓存，每步调用一次。"""
        lengths = self.motion_lengths[self.motion_indices]
        t = torch.minimum(self.time_steps, lengths - 1)
        idx = self.motion_offsets[self.motion_indices] + t
        self._cached_joint_pos = self.motion_tensors["joint_pos"][idx]
        self._cached_joint_vel = self.motion_tensors["joint_vel"][idx]
        self._cached_body_pos_w = self.motion_tensors["body_pos_w"][idx] + self._env.scene.env_origins[:, None, :]
        self._cached_body_quat_w = self.motion_tensors["body_quat_w"][idx]
        self._cached_body_lin_vel_w = self.motion_tensors["body_lin_vel_w"][idx]
        self._cached_body_ang_vel_w = self.motion_tensors["body_ang_vel_w"][idx]

    def _assign_motion(self, env_ids: torch.Tensor):
        """为指定环境按时长+学习难度加权随机选择一个运动序列并重置时间步。"""
        if len(env_ids) == 0:
            return
        # 计算存活比例：avg_survival / min(motion_length, timeout)，比例越低学得越差
        survival_ratio = self.motion_avg_survival_time / self.motion_effective_lengths.float().clamp(min=1)
        survival_ratio = survival_ratio.clamp(0, 1)  # 限制在 [0, 1]
        # 学习难度 = 1 - 存活比例，难度越高需要更多采样
        difficulty = 1 - survival_ratio
        # adaptive_weight = base_weight * (1 + boost * difficulty)
        boost = self.cfg.motion_difficulty_boost
        adaptive_weights = self.motion_sample_weights * (1 + boost * difficulty)
        self.adaptive_weights = adaptive_weights / adaptive_weights.sum()  # 归一化
        rand_idx = torch.multinomial(self.adaptive_weights, len(env_ids), replacement=True)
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
        """按序列汇总失败率（终止标记），做滑动平均并可选打印。"""
        self._motion_metrics_step += 1

        # 可选打印：按存活比例从低到高（学得最差的排前面）
        if (
            self.cfg.motion_metrics_log_interval > 0
            and self._motion_metrics_step % self.cfg.motion_metrics_log_interval == 0
        ):
            # 计算存活比例：avg_survival / min(motion_length, timeout)
            survival_ratio = self.motion_avg_survival_time / self.motion_effective_lengths.float().clamp(min=1)
            
            sorted_indices = torch.argsort(self.motion_avg_survival_time, descending=False)  # 从低到高
            top_k = len(sorted_indices)
            header = f"[MotionStats @ step {self._motion_metrics_step}] Top {top_k} by difficulty (lowest survival_ratio)"
            print(header)
            for rank, idx in enumerate(sorted_indices[:top_k]):
                i = int(idx.item())
                ratio = survival_ratio[i].item()
                prob = self.adaptive_weights[i].item()
                eff_len = self.motion_effective_lengths[i].item()
                line_parts = [
                    f"  #{rank + 1} {Path(self.motion_files[i]).name}",
                    f"survival={ratio:.1%}",
                    f"({self.motion_avg_survival_time[i].item():.0f}/{eff_len:.0f})",
                    f"sample_prob={prob:.2%}",
                ]
                print(" ".join(line_parts))

    def _update_bin_failed_counts(self, env_ids: torch.Tensor):
        """用终止前的 motion/time_steps 更新失败 bin 统计和存活时间（在 _assign_motion 之前调用）。"""
        if len(env_ids) == 0:
            return
        motion_idxs = self.motion_indices[env_ids]
        unique_motion, inverse = torch.unique(motion_idxs, return_inverse=True)
        alpha = self.cfg.motion_metrics_alpha

        for u_idx, motion_idx in enumerate(unique_motion):
            mask = inverse == u_idx
            selected_envs = env_ids[mask]
            if len(selected_envs) == 0:
                continue

            bin_count = self.bin_counts[motion_idx]
            motion_length = self.motion_lengths[motion_idx]
            time_steps_sel = self.time_steps[selected_envs]
            start_steps_sel = self.start_time_steps[selected_envs]

            # 更新平均存活时间（滑动平均）：存活时间 = 当前时间步 - 起始时间步
            survival_time = (time_steps_sel - start_steps_sel).float()
            avg_survival = survival_time.mean()
            self.motion_avg_survival_time[motion_idx] = (
                alpha * avg_survival + (1 - alpha) * self.motion_avg_survival_time[motion_idx]
            )

            episode_failed = self._env.termination_manager.terminated[selected_envs]
            if torch.any(episode_failed):
                current_bin_index = torch.clamp(
                    (time_steps_sel * bin_count) // max(motion_length, 1), 0, bin_count - 1
                )
                fail_bins = current_bin_index[episode_failed]
                self._current_bin_failed[motion_idx].zero_()
                self._current_bin_failed[motion_idx, :bin_count] = torch.bincount(fail_bins, minlength=bin_count).float()

    def _adaptive_sampling(self, env_ids: torch.Tensor):
        """基于已更新的失败统计，为 env_ids 采样新的时间步（在 _assign_motion 之后调用）。"""
        if len(env_ids) == 0:
            return

        motion_idxs = self.motion_indices[env_ids]
        unique_motion, inverse = torch.unique(motion_idxs, return_inverse=True)

        for u_idx, motion_idx in enumerate(unique_motion):
            mask = inverse == u_idx
            selected_envs = env_ids[mask]
            if len(selected_envs) == 0:
                continue

            bin_count = int(self.bin_counts[motion_idx].item())
            bin_failed_count = self.bin_failed_counts[motion_idx, :bin_count]
            motion_length = self.motion_lengths[motion_idx]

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
            # # 调试打印：查看最可能的 bin 及其概率
            # if self.cfg.motion_metrics_log_interval > 0 and self._motion_metrics_step % self.cfg.motion_metrics_log_interval == 0:
            #     print(
            #         f"[SamplingDebug] motion_idx={int(motion_idx)} "
            #         f"imax_raw={int(imax)} "
            #         f"imax_norm={(imax.float() / bin_count).item():.4f} "
            #         f"pmax={pmax.item():.4f} "
            #         f"bin_count={bin_count}"
            #     )

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.tensor(list(env_ids), device=self.device, dtype=torch.long)
        # 先用终止前的 motion/time_steps 更新失败统计
        self._update_bin_failed_counts(env_ids)
        # 重新分配 motion（会重置 time_steps 为 0）
        self._assign_motion(env_ids)
        # 基于更新后的失败统计采样新时间步
        self._adaptive_sampling(env_ids)
        # 记录新 episode 的起始时间步
        self.start_time_steps[env_ids] = self.time_steps[env_ids].clone()
        self._resample_normal_command(env_ids)
         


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
    
    def _update_command(self):
        # 频率抖动：有概率跳过（+0）或快进（+2），模拟不稳定采样
        if self.cfg.motion_freq_jitter_prob > 0:
            jitter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            rand = torch.rand(self.num_envs, device=self.device)
            # 一半概率跳过，一半概率快进
            jitter_mask = rand < self.cfg.motion_freq_jitter_prob
            jitter[jitter_mask] = torch.where(
                torch.rand(jitter_mask.sum(), device=self.device) < 0.5,
                torch.tensor(-1, device=self.device),  # 跳过：本帧不推进
                torch.tensor(1, device=self.device),   # 快进：推进2帧
            )
            self.time_steps += 1 + jitter
        else:
            self.time_steps += 1
        
        motion_lengths = self.motion_lengths[self.motion_indices]
        env_ids = torch.where(self.time_steps >= motion_lengths)[0]
        self._resample_command(env_ids)
        # resample 后 motion_indices/time_steps 可能变化，刷新缓存
        self._refresh_motion_cache()

        num_bodies = len(self.cfg.body_names)
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].expand(-1, num_bodies, -1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].expand(-1, num_bodies, -1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].expand(-1, num_bodies, -1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].expand(-1, num_bodies, -1)

        delta_pos_w = robot_anchor_pos_w_repeat.clone()
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        self.body_quat_relative_w = quat_mul(delta_ori_w, self.body_quat_w)
        self.body_pos_relative_w = delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat)

        # 向量化更新 bin_failed_counts（2D 张量操作，无循环）
        alpha = self.cfg.adaptive_alpha
        self.bin_failed_counts = alpha * self._current_bin_failed + (1 - alpha) * self.bin_failed_counts
        self._current_bin_failed.zero_()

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
    
    # 频率抖动：模拟不稳定的采样频率
    motion_freq_jitter_prob: float = 0.5  # 发生抖动的概率（0=禁用）

    # 学习难度对采样权重的提升系数：weight = base * (1 + boost * difficulty)
    # difficulty = 1 - (avg_survival / effective_length)，越低学得越差
    # 0 = 只按时长采样，值越大学得差的片段被采样越多
    motion_difficulty_boost: float = 5.0

    # 每个运动序列统计的滑动平均系数（0-1，越大越跟踪近期）
    motion_metrics_alpha: float = 0.05

    # 多少次 _update_metrics 打印一次 motion stats（<=0 表示不打印）
    motion_metrics_log_interval: int = 200

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
