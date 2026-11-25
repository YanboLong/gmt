from __future__ import annotations

import csv
import math
import numpy as np
import os
import torch
from collections.abc import Sequence
from dataclasses import MISSING, field
from pathlib import Path
from typing import TYPE_CHECKING

_MOTION_TENSOR_ATTRS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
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
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.markers import VisualizationMarkers

from whole_body_tracking.utils.storage_safety import optional_output


class MotionLoader:
    """单条 motion 的 CPU/GPU 张量容器；加载时只保留 ``body_indexes`` 对应的刚体。"""

    def __init__(
        self,
        motion_file: str,
        body_indexes: Sequence[int],
        device: str = "cpu",
        *,
        joint_names: Sequence[str] | None = None,
        body_names: Sequence[str] | None = None,
    ):
        assert os.path.isfile(motion_file), f"Invalid file path: {motion_file}"
        data = np.load(motion_file)
        from whole_body_tracking.utils.helpers import as_xyzw_quats, npz_scalar
        from whole_body_tracking.utils.motion_data import load_motion_arrays

        self.fps = npz_scalar(data["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Motion fps must be finite and positive")
        if isinstance(body_indexes, torch.Tensor):
            body_idx = body_indexes.detach().cpu().tolist()
        else:
            body_idx = list(body_indexes)

        # 带 joint_names/body_names 的文件（A3U）按名称对齐到机器人。
        # 没有名称的旧文件仍用 body_indexes 按下标切片，不改关节顺序。
        arrays, quat_order = load_motion_arrays(data, body_idx, joint_names, body_names)
        self.joint_pos = torch.tensor(arrays["joint_pos"], dtype=torch.float32, device=device)
        self.joint_vel = torch.tensor(arrays["joint_vel"], dtype=torch.float32, device=device)
        self._body_pos_w = torch.tensor(arrays["body_pos_w"], dtype=torch.float32, device=device)
        body_quat_w, _ = as_xyzw_quats(arrays["body_quat_w"], quat_order)
        self._body_quat_w = torch.tensor(body_quat_w, dtype=torch.float32, device=device)
        self._body_lin_vel_w = torch.tensor(arrays["body_lin_vel_w"], dtype=torch.float32, device=device)
        self._body_ang_vel_w = torch.tensor(arrays["body_ang_vel_w"], dtype=torch.float32, device=device)
        self._body_indexes = body_idx
        self.time_step_total = self.joint_pos.shape[0]
        data.close()

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w


class _MotionTensorSlice:
    """``motion_tensors`` 上的一段零拷贝视图，供 AMP / ONNX 导出复用，不重复占显存。"""

    __slots__ = ("time_step_total", "fps", "_start", "_end", "_tensors")

    def __init__(self, tensors: dict[str, torch.Tensor], start: int, end: int, fps: float):
        self._tensors = tensors
        self._start = start
        self._end = end
        self.time_step_total = end - start
        self.fps = fps

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._tensors["joint_pos"][self._start : self._end]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self._tensors["joint_vel"][self._start : self._end]

    @property
    def _body_pos_w(self) -> torch.Tensor:
        return self._tensors["body_pos_w"][self._start : self._end]

    @property
    def _body_quat_w(self) -> torch.Tensor:
        return self._tensors["body_quat_w"][self._start : self._end]

    @property
    def _body_lin_vel_w(self) -> torch.Tensor:
        return self._tensors["body_lin_vel_w"][self._start : self._end]

    @property
    def _body_ang_vel_w(self) -> torch.Tensor:
        return self._tensors["body_ang_vel_w"][self._start : self._end]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        reference_names = getattr(cfg, "reference_joint_names", None)
        self.reference_joint_ids = (
            [self.robot.joint_names.index(name) for name in reference_names] if reference_names else slice(None)
        )
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0], dtype=torch.long, device=self.device
        )

        motion_files, folder_infos = self._resolve_motion_source()
        motion_lengths_list = self._load_motion_bank(motion_files, folder_infos)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.start_time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 记录起始时间步
        # 起始帧，不随频率抖动平移；用于统计本段 episode 走过了哪些 bin。
        self._episode_start_frames = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.motion_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 3] = 1.0  # Isaac Lab 3.0 xyzw identity

        # 缓存 motion 数据，避免每次属性访问都重新 gather
        num_joints = self.motion_loaders[0].joint_pos.shape[1]
        num_bodies = len(cfg.body_names)
        self._cached_joint_pos = torch.zeros(self.num_envs, num_joints, device=self.device)
        self._cached_joint_vel = torch.zeros(self.num_envs, num_joints, device=self.device)
        self._cached_body_pos_w = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        self._cached_body_quat_w = torch.zeros(self.num_envs, num_bodies, 4, device=self.device)
        self._cached_body_lin_vel_w = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        self._cached_body_ang_vel_w = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)
        self._num_bodies = num_bodies
        self._all_env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._env_origins = env.scene.env_origins
        self._delta_pos_w = torch.zeros(self.num_envs, num_bodies, 3, device=self.device)

        self._init_motion_bins(motion_lengths_list)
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
        self.metrics["error_body_pos_global"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot_global"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["mpjpe"] = torch.zeros(self.num_envs, device=self.device)  # Mean Per-Joint Position Error (mm)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)
        # 整段 episode 的平均误差（上面的 error_* 只是重置前最后一帧）。
        # 基类 reset() 记录均值并清零 metrics，计数器在本类 reset() 里同步清零。
        self._ep_metric_names = (
            "ep_error_anchor_xy",
            "ep_error_anchor_rot",
            "ep_error_body_pos",
            "ep_error_body_rot",
            "ep_error_joint_pos_rms",
        )
        for name in self._ep_metric_names:
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        self._ep_metric_steps = torch.zeros(self.num_envs, device=self.device)

        self._init_motion_statistics(motion_files, folder_infos)
        self._motion_metrics_step = 0

        # Warmup + Ramp 调度：全局仿真步数
        self.sim_dt = env.cfg.decimation * env.cfg.sim.dt
        self._global_sim_step = 0

        # 频率抖动冷却：记录每个 env 上次被 jitter 的全局步数，用于 cooldown
        self._last_jitter_global_step = torch.full(
            (self.num_envs,), -100000, dtype=torch.long, device=self.device
        )

        # 运动级别采样概率（用于 metrics 跟踪）
        self.metrics["motion_sampling_prob_entropy"] = torch.zeros(self.num_envs, device=self.device)
        if self._tracking_sampling_enabled:
            self.metrics["sampling_tracking_error_mean"] = torch.zeros(self.num_envs, device=self.device)
            self.metrics["sampling_tracking_error_max"] = torch.zeros(self.num_envs, device=self.device)

        # 初始为每个环境随机分配一个运动序列
        self._assign_motion(self._all_env_ids)
        if self.cfg.play_mode:
            self.time_steps.zero_()
            self.start_time_steps.zero_()
        # 初始化缓存
        self._refresh_motion_cache()

    def _resolve_motion_source(self):
        motion_files: list[str] = []
        # config.yaml: (dataset_name, optional weight, files); None keeps global frame weighting.
        folder_infos: list[tuple[str, float | None, list[str]]] | None = None

        if self.cfg.motion_file:
            from whole_body_tracking.utils.motion_data import resolve_motion_source
            from whole_body_tracking.utils.motion_config import read_data_config

            if read_data_config(self.cfg.motion_file) is not None:
                from whole_body_tracking.utils.motion_catalog import load_catalogue, pool_sources
                from whole_body_tracking.utils.motion_sampling_weights import SamplingWeights

                catalogue = load_catalogue(self.cfg.motion_file)
                self._indexed_sampling_weights = SamplingWeights(catalogue, self.cfg.motion_file, device=self.device)
                return pool_sources(catalogue, range(len(catalogue["motions"])),
                                    dataset_weights=self._indexed_sampling_weights.dataset_prior_weights)

            motion_files, folder_infos = resolve_motion_source(self.cfg.motion_file)

        return motion_files, folder_infos

    def _load_motion_file(self, motion_file):
        return MotionLoader(
            motion_file=motion_file,
            body_indexes=self.body_indexes,
            device="cpu",
            joint_names=getattr(self.cfg, "reference_joint_names", None) or self.robot.joint_names,
            body_names=self.cfg.body_names,
        )

    def _load_motion_bank(self, motion_files, folder_infos):
        """Load only the supplied working set; v0 supplies the entire dataset."""
        assert len(motion_files) > 0, "motion_file 必须指定包含动作的文件、目录或 YAML 配置"
        print(f"[MotionCommand] Loading {len(motion_files)} motion files from {self.cfg.motion_file}", flush=True)

        # CPU 逐文件加载 → 单次 cat → 一次上传 GPU，避免「每文件一个 MotionLoader@GPU + motion_tensors」双份显存。
        motion_lengths_list: list[int] = []
        motion_fps_list: list[float] = []
        cpu_parts: dict[str, list[torch.Tensor]] = {attr: [] for attr in _MOTION_TENSOR_ATTRS}
        for mf in motion_files:
            loader = self._load_motion_file(mf)
            motion_lengths_list.append(loader.time_step_total)
            motion_fps_list.append(loader.fps)
            for attr in _MOTION_TENSOR_ATTRS:
                cpu_parts[attr].append(getattr(loader, attr))
            del loader

        self.num_motions = len(motion_files)
        self.motion_lengths = torch.tensor(motion_lengths_list, device=self.device, dtype=torch.long)
        self.motion_offsets = torch.zeros(self.num_motions + 1, device=self.device, dtype=torch.long)
        self.motion_offsets[1:] = torch.cumsum(self.motion_lengths, dim=0)
        self.motion_tensors = {
            attr: torch.cat(cpu_parts[attr], dim=0).to(self.device) for attr in _MOTION_TENSOR_ATTRS
        }
        del cpu_parts
        self.motion_loaders = [
            _MotionTensorSlice(
                self.motion_tensors,
                int(self.motion_offsets[i].item()),
                int(self.motion_offsets[i + 1].item()),
                motion_fps_list[i],
            )
            for i in range(self.num_motions)
        ]
        total_frames = int(self.motion_offsets[-1].item())
        motion_bytes = sum(t.numel() * t.element_size() for t in self.motion_tensors.values())
        print(
            f"[MotionCommand] motion bank: {self.num_motions} files, {total_frames} frames, "
            f"GPU ≈ {motion_bytes / (1024 ** 2):.1f} MiB (single copy)"
        )
        # 计算 episode 最大步数（timeout）
        self.max_episode_steps = int(self._env.max_episode_length)
        # 有效时长 = min(motion_length, timeout)，用于计算存活比例
        self.motion_effective_lengths = torch.minimum(
            self.motion_lengths, 
            torch.tensor(self.max_episode_steps, device=self.device)
        )
        # Explicit dataset weights select folder priors; omitted weights preserve global frame weighting.
        if folder_infos and folder_infos[0][1] is not None:
            print(f"[MotionCommand] Sampling configuration: {len(folder_infos)} folders")
            weights_list: list[float] = []
            idx = 0
            for _folder_name, folder_weight, file_paths in folder_infos:
                n = len(file_paths)
                folder_duration = float(self.motion_lengths[idx : idx + n].sum().item())
                if folder_duration > 0:
                    for i in range(n):
                        weights_list.append(folder_weight * (self.motion_lengths[idx + i].float().item() / folder_duration))
                else:
                    weights_list.extend([folder_weight / n] * n)
                idx += n
            w = torch.tensor(weights_list, dtype=torch.float32, device=self.device)
            self.motion_sample_weights = w / w.sum()
        else:
            self.motion_sample_weights = self.motion_lengths.float() / self.motion_lengths.sum().float()
        self.adaptive_weights = self.motion_sample_weights.clone()
        return motion_lengths_list

    def _init_motion_bins(self, motion_lengths_list):
        sim_dt = float(self._env.cfg.decimation * self._env.cfg.sim.dt)
        bin_dur = self.cfg.adaptive_bin_duration_s
        if bin_dur is not None and bin_dur > 0:
            self.bin_counts = torch.tensor(
                [
                    max(1, int(math.ceil(length * sim_dt / bin_dur)))
                    for length in motion_lengths_list
                ],
                device=self.device,
                dtype=torch.long,
            )
        else:
            self.bin_counts = torch.tensor(
                [int(length // (1 / sim_dt)) + 1 for length in motion_lengths_list],
                device=self.device,
                dtype=torch.long,
            )
        self.max_bin_count = int(self.bin_counts.max().item())
        # 2D 张量: (num_motions, max_bin_count)，多余部分为 0
        self.bin_failed_counts = torch.zeros(self.num_motions, self.max_bin_count, dtype=torch.float, device=self.device)
        self.bin_total_counts = torch.zeros(self.num_motions, self.max_bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.num_motions, self.max_bin_count, dtype=torch.float, device=self.device)
        self._current_bin_total = torch.zeros(self.num_motions, self.max_bin_count, dtype=torch.float, device=self.device)
        # 每个 clip 的每个 bin 被抽成起始帧的次数。只在写 CSV 时读，热路径只做 index_add。
        self.bin_start_counts = torch.zeros(self.num_motions, self.max_bin_count, dtype=torch.float, device=self.device)
        # 跟踪误差采样：每个 env 在本段 episode 里按 bin 累加身体位置误差，段落结束时再滑进 clip/bin 的均值。
        # difficulty_power 为 0 时不分配、不累计，采样退回纯时长。
        self._tracking_sampling_enabled = self.cfg.difficulty_power > 0.0
        if self._tracking_sampling_enabled:
            self._env_bin_error_sum = torch.zeros(self.num_envs, self.max_bin_count, device=self.device)
            self._env_bin_steps = torch.zeros(self.num_envs, self.max_bin_count, device=self.device)
            self.motion_avg_tracking_error = torch.zeros(self.num_motions, device=self.device)
            self.motion_tracking_steps = torch.zeros(self.num_motions, device=self.device)
            self.bin_tracking_error = torch.zeros(self.num_motions, self.max_bin_count, device=self.device)
            self.bin_tracking_steps = torch.zeros(self.num_motions, self.max_bin_count, device=self.device)

    def _init_motion_statistics(self, motion_files, folder_infos):
        # 每个运动序列的平均存活时间（滑动平均）- 必须在 _assign_motion 之前初始化
        self.motion_avg_survival_time = torch.zeros(self.num_motions, device=self.device, dtype=torch.float32)
        self.motion_files = motion_files  # 记录文件名用于日志
        # 按 config 子文件夹分组 motion 索引（用 config 的 folder_name，避免嵌套子目录导致 Path.parent.name 错误）
        self._folder_to_indices: dict[str, list[int]] = {}
        self._folder_to_config_weight: dict[str, float] = {}
        if folder_infos is not None:
            idx = 0
            for folder_name, folder_weight, file_paths in folder_infos:
                n = len(file_paths)
                for _ in range(n):
                    self._folder_to_indices.setdefault(folder_name, []).append(idx)
                    idx += 1
                if folder_weight is not None:
                    self._folder_to_config_weight[folder_name] = folder_weight
        else:
            for i, mf in enumerate(motion_files):
                folder_name = Path(mf).parent.name
                self._folder_to_indices.setdefault(folder_name, []).append(i)

        # 启动时打印各文件夹的初始采样目标（纯 prob_uniform，不含自适应分量）
        if self._folder_to_config_weight:
            total_cfg = sum(self._folder_to_config_weight.values())
            init_strs = [f"{fn}={self.motion_sample_weights[self._folder_to_indices[fn]].sum().item():.1%} (cfg={w / total_cfg:.1%})" for fn, w in sorted(self._folder_to_config_weight.items())]
            print(f"[MotionCommand] 初始采样权重(prob_uniform): {', '.join(init_strs)}")

        # 新颖性采样：记录每个运动序列被分配的次数
        self.motion_assigned_counts = torch.zeros(self.num_motions, dtype=torch.float32, device=self.device)
        # 失败率封顶：记录每个运动序列的失败次数和采样次数
        self.motion_fail_counts = torch.zeros(self.num_motions, dtype=torch.float32, device=self.device)
        self.motion_sample_counts = torch.zeros(self.num_motions, dtype=torch.float32, device=self.device)

    def set_global_sim_step(self, step: int) -> None:
        """Resume 时设置实际已执行的仿真步数，使 warmup/ramp/curriculum 调度正确。

        Args:
            step: 累计全局仿真步数，通常为 current_learning_iteration * num_steps_per_env
        """
        self._global_sim_step = step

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

    def _get_window_indices(self, num_past: int, num_future: int, step: int = 1) -> torch.Tensor:
        """计算前N帧 + 当前帧 + 后N帧的全局索引。
        
        返回索引顺序：[t-num_past*step, ..., t-step, t, t+step, ..., t+num_future*step]
        
        Args:
            num_past: 过去帧数量
            num_future: 未来帧数量
            step: 相邻两帧的时间步间隔。step=1 为连续帧，step=2 为隔一帧取一帧。
            
        Returns:
            全局索引张量，形状为 (num_envs, num_past + 1 + num_future)
        """
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        lengths = self.motion_lengths[self.motion_indices]
        # 过去帧偏移: [-num_past*step, ..., -step]，当前帧: [0]，未来帧: [step, ..., num_future*step]
        offsets = torch.arange(
            -num_past * step, num_future * step + 1, step, device=self.device
        )
        # 计算局部时间步，clamp到[0, length-1]
        t = torch.clamp(self.time_steps[:, None] + offsets, min=0)
        t = torch.minimum(t, lengths[:, None] - 1)
        return self.motion_offsets[self.motion_indices][:, None] + t  # (num_envs, num_past + 1 + num_future)

    def get_window_frames(
        self,
        attr: str,
        num_past: int = 4,
        num_future: int = 4,
        indices: torch.Tensor | None = None,
        step: int = 1,
    ) -> torch.Tensor:
        """获取前N帧 + 当前帧 + 后N帧的数据。
        
        Args:
            attr: motion 张量属性名
            num_past: 过去帧数量
            num_future: 未来帧数量
            indices: 预计算的索引，可复用避免重复计算
            step: 相邻两帧的时间步间隔
            
        Returns:
            形状为 (num_envs, num_past + 1 + num_future, *feature_shape) 的张量
        """
        if indices is None:
            indices = self._get_window_indices(num_past, num_future, step)
        num_frames = indices.shape[1]
        tensor = self.motion_tensors[attr]
        frames = tensor[indices.view(-1)].view(self.num_envs, num_frames, *tensor.shape[1:])
        if attr == "body_pos_w":
            frames = frames + self._env.scene.env_origins[:, None, None, :]
        return frames

    def get_window_frames_batch(
        self,
        attrs: list[str],
        num_past: int = 4,
        num_future: int = 4,
        step: int = 1,
    ) -> dict[str, torch.Tensor]:
        """批量获取多个属性的窗口帧（前N + 当前 + 后N），共享索引计算。
        
        Args:
            attrs: motion 张量属性名列表
            num_past: 过去帧数量
            num_future: 未来帧数量
            step: 相邻两帧的时间步间隔
            
        Returns:
            字典，key为属性名，value为形状 (num_envs, num_past + 1 + num_future, *feature_shape) 的张量
        """
        indices = self._get_window_indices(num_past, num_future, step)
        return {attr: self.get_window_frames(attr, num_past, num_future, indices, step) for attr in attrs}

    @property
    def joint_pos(self) -> torch.Tensor:
        return self._cached_joint_pos

    @property
    def joint_pos_rel(self) -> torch.Tensor:
        return self.joint_pos - self.robot_joint_default_pos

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

    def _refresh_motion_cache(self, env_ids: torch.Tensor | None = None):
        """刷新 motion 数据缓存，每步调用一次。
        
        Args:
            env_ids: 如果提供，只刷新指定环境的缓存；否则刷新所有环境
        """
        lengths = self.motion_lengths[self.motion_indices]
        t = torch.minimum(self.time_steps, lengths - 1)
        idx = self.motion_offsets[self.motion_indices] + t

        if env_ids is None:
            self._cached_joint_pos.copy_(self.motion_tensors["joint_pos"][idx])
            self._cached_joint_vel.copy_(self.motion_tensors["joint_vel"][idx])
            self._cached_body_pos_w.copy_(self.motion_tensors["body_pos_w"][idx])
            self._cached_body_pos_w.add_(self._env_origins[:, None, :])
            self._cached_body_quat_w.copy_(self.motion_tensors["body_quat_w"][idx])
            self._cached_body_lin_vel_w.copy_(self.motion_tensors["body_lin_vel_w"][idx])
            self._cached_body_ang_vel_w.copy_(self.motion_tensors["body_ang_vel_w"][idx])
            self._lift_cached_bodies_above_ground()
            return

        if env_ids.numel() == 0:
            return

        self._cached_joint_pos[env_ids] = self.motion_tensors["joint_pos"][idx[env_ids]]
        self._cached_joint_vel[env_ids] = self.motion_tensors["joint_vel"][idx[env_ids]]
        self._cached_body_pos_w[env_ids] = (
            self.motion_tensors["body_pos_w"][idx[env_ids]] + self._env_origins[env_ids, None, :]
        )
        self._cached_body_quat_w[env_ids] = self.motion_tensors["body_quat_w"][idx[env_ids]]
        self._cached_body_lin_vel_w[env_ids] = self.motion_tensors["body_lin_vel_w"][idx[env_ids]]
        self._cached_body_ang_vel_w[env_ids] = self.motion_tensors["body_ang_vel_w"][idx[env_ids]]
        self._lift_cached_bodies_above_ground(env_ids)

    def _motion_sampling_progress(self) -> float:
        """返回运动级别采样权重的 ramp 进度 [0, 1]。
        
        训练初期失败统计噪声大（几乎所有都失败），所以从均匀采样开始，
        逐步增加难度和新颖性权重。
        """
        warmup_s = float(self.cfg.motion_sampling_warmup_s)
        ramp_s = float(self.cfg.motion_sampling_ramp_s)
        warmup_steps = max(0, int(round(warmup_s / max(self.sim_dt, 1e-12))))
        ramp_steps = max(0, int(round(ramp_s / max(self.sim_dt, 1e-12))))

        if self._global_sim_step <= warmup_steps:
            return 0.0
        if ramp_steps <= 0:
            return 1.0

        x = float(self._global_sim_step - warmup_steps) / float(ramp_steps)
        x = max(0.0, min(1.0, x))

        schedule = str(self.cfg.motion_sampling_schedule).lower()
        if schedule == "cosine":
            return 0.5 - 0.5 * math.cos(math.pi * x)
        # default: linear
        return x

    def _in_motion_sampling_warmup(self) -> bool:
        """是否仍在运动级别采样的 warmup 窗口内。"""
        warmup_s = float(self.cfg.motion_sampling_warmup_s)
        warmup_steps = max(0, int(round(warmup_s / max(self.sim_dt, 1e-12))))
        return self._global_sim_step <= warmup_steps

    def _current_bin_index(self) -> torch.Tensor:
        """当前帧所在的 bin，换算与 ``_update_bin_failed_counts`` 一致。"""
        bin_count = self.bin_counts[self.motion_indices]
        motion_length = self.motion_lengths[self.motion_indices].clamp(min=1)
        bins = (self.time_steps * bin_count) // motion_length
        return torch.minimum(bins, bin_count - 1).clamp(min=0)

    def _valid_metric_frame(self) -> torch.Tensor:
        """刚 reset 的 env 这一帧还拿着上一条 motion 的 body_pos_relative_w（要到 _update_command 才刷新），
        误差不可信，不计入整段统计。"""
        return self._env.episode_length_buf > 0

    def _accumulate_tracking_error(self, valid: torch.Tensor) -> None:
        """把这一帧的身体位置误差记到当前 bin。warmup 和 play 不记，避免冷启动的摔倒误差占住均值。"""
        if not self._tracking_sampling_enabled or self.cfg.play_mode or self._in_motion_sampling_warmup():
            return
        weight = valid.float()
        # 相对系的身体位置误差看不见「没跳起来」：参考和机器人都以各自 anchor 为原点。
        # 加上 anchor 高度误差，起跳高度、下蹲深度不够才会体现在采样误差里。
        error = self.metrics["error_body_pos"]
        if self.cfg.tracking_anchor_z_weight > 0.0:
            error = error + self.cfg.tracking_anchor_z_weight * (
                self.anchor_pos_w[:, 2] - self.robot_anchor_pos_w[:, 2]
            ).abs()
        # 炸飞、穿地会到几十米。不封顶的话单帧峰值会把全体均值抬高，
        # 5 cm 和 10 cm 的差别在 P_track 里变成 0。
        if self.cfg.tracking_error_clip > 0.0:
            error = error.clamp(max=self.cfg.tracking_error_clip)
        error = error * weight
        flat = self._all_env_ids * self.max_bin_count + self._current_bin_index()
        self._env_bin_error_sum.view(-1).index_add_(0, flat, error)
        self._env_bin_steps.view(-1).index_add_(0, flat, weight)

    def _flush_tracking_error(self, env_ids: torch.Tensor, motion_idxs: torch.Tensor, keep: torch.Tensor) -> None:
        """段落结束时，用这些 env 的整段平均误差更新各自 clip 和经过的 bin（按 clip 聚合后各做一次 EMA）。

        ``keep`` 为 False 的段落（摔倒终止）只清空不计入：倒地前的大误差已经由失败率负责，
        再记进来会让跟踪分量重复偏向同一批会摔的 clip。
        """
        if not self._tracking_sampling_enabled:
            return
        weight = keep.float()
        sums = self._env_bin_error_sum[env_ids] * weight[:, None]
        counts = self._env_bin_steps[env_ids] * weight[:, None]
        self._env_bin_error_sum[env_ids] = 0
        self._env_bin_steps[env_ids] = 0
        alpha = self.cfg.motion_metrics_alpha

        total_sums = torch.zeros_like(self.bin_tracking_error).index_add_(0, motion_idxs, sums)
        total_counts = torch.zeros_like(self.bin_tracking_steps).index_add_(0, motion_idxs, counts)
        bin_mean = total_sums / total_counts.clamp(min=1e-12)
        old = self.bin_tracking_error
        mixed = torch.where(self.bin_tracking_steps <= 0, bin_mean, alpha * bin_mean + (1.0 - alpha) * old)
        self.bin_tracking_error = torch.where(total_counts > 0, mixed, old)
        self.bin_tracking_steps += total_counts

        ep_counts = counts.sum(dim=1)
        valid = (ep_counts > 0).float()
        ep_means = sums.sum(dim=1) / ep_counts.clamp(min=1e-12)
        clip_sum = torch.zeros_like(self.motion_avg_tracking_error).index_add_(0, motion_idxs, ep_means * valid)
        clip_n = torch.zeros_like(self.motion_avg_tracking_error).index_add_(0, motion_idxs, valid)
        batch_mean = clip_sum / clip_n.clamp(min=1.0)
        cur = self.motion_avg_tracking_error
        ema = torch.where(self.motion_tracking_steps <= 0, batch_mean, alpha * batch_mean + (1.0 - alpha) * cur)
        self.motion_avg_tracking_error = torch.where(clip_n > 0, ema, cur)
        self.motion_tracking_steps.index_add_(0, motion_idxs, ep_counts)

    def _assign_motion(self, env_ids: torch.Tensor):
        """为指定环境按「时长 × 难度倍数」选择运动序列并重置时间步。见 ``_clip_sampling_terms``。"""
        if len(env_ids) == 0:
            return

        num_bins = self.num_motions
        if num_bins == 0:
            return

        terms = self._clip_sampling_terms()
        adaptive_weights = terms["weights"]
        if self._tracking_sampling_enabled:
            self.metrics["sampling_tracking_error_mean"].copy_(terms["observed_mean"].expand(self.num_envs))
            self.metrics["sampling_tracking_error_max"].copy_(terms["observed_max"].expand(self.num_envs))

        self.adaptive_weights = adaptive_weights
        rand_idx = torch.multinomial(self.adaptive_weights, len(env_ids), replacement=True)
        self.motion_indices[env_ids] = rand_idx
        self.time_steps[env_ids] = 0

        # 更新分配计数（CSV 里的已采份额）
        self.motion_assigned_counts.index_add_(
            0, rand_idx, torch.ones_like(rand_idx, dtype=self.motion_assigned_counts.dtype)
        )

        # 更新采样概率的 metrics
        entropy = -(adaptive_weights * (adaptive_weights + 1e-12).log()).sum()
        norm_entropy = entropy / max(math.log(max(num_bins, 1)), 1e-12)
        self.metrics["motion_sampling_prob_entropy"].copy_(norm_entropy.expand(self.num_envs))

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch[:, self.reference_joint_ids]

    @property
    def robot_joint_default_pos(self) -> torch.Tensor:
        return self.robot.data.default_joint_pos.torch[:, self.reference_joint_ids]

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel.torch[:, self.reference_joint_ids]

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w.torch[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w.torch[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w.torch[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w.torch[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_pos_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_quat_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_lin_vel_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_ang_vel_w.torch[:, self.robot_anchor_body_index]

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        self._ep_metric_steps[slice(None) if env_ids is None else env_ids] = 0.0
        return extras

    def _update_metrics(self):
        """每步写入跟踪误差。Episode 结束时基类 reset() 会取这些值的均值再清零。

        motion stats 的打印仍由 ``motion_metrics_log_interval`` 控制，不决定误差是否更新。
        """
        self._motion_metrics_step += 1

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
        self.metrics["error_body_pos_global"] = torch.norm(self.body_pos_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot_global"] = quat_error_magnitude(self.body_quat_w, self.robot_body_quat_w).mean(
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

        # MPJPE (Mean Per-Joint Position Error): root-relative, in millimeters (mm)
        self.metrics["mpjpe"] = (
            torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(dim=-1) * 1000.0
        )

        step_errors = {
            "ep_error_anchor_xy": torch.norm(self.anchor_pos_w[:, :2] - self.robot_anchor_pos_w[:, :2], dim=-1),
            "ep_error_anchor_rot": self.metrics["error_anchor_rot"],
            "ep_error_body_pos": self.metrics["error_body_pos"],
            "ep_error_body_rot": self.metrics["error_body_rot"],
            "ep_error_joint_pos_rms": self.metrics["error_joint_pos"] / math.sqrt(self.joint_pos.shape[-1]),
        }
        valid = self._valid_metric_frame()
        weight = valid.float()
        self._ep_metric_steps += weight
        inv_n = weight / self._ep_metric_steps.clamp(min=1.0)
        for name, value in step_errors.items():
            self.metrics[name] += (value - self.metrics[name]) * inv_n
        self._accumulate_tracking_error(valid)

        if (
            self.cfg.motion_metrics_log_interval > 0
            and self._motion_metrics_step % self.cfg.motion_metrics_log_interval == 0
        ):
            self._update_motion_stats()
        if (
            self.cfg.sampling_stats_csv_interval > 0
            and self._motion_metrics_step % self.cfg.sampling_stats_csv_interval == 0
        ):
            self._save_sampling_stats_csv()

    def _update_motion_stats(self):
        
        # 计算存活比例：avg_survival / min(motion_length, timeout)
        survival_ratio = self.motion_avg_survival_time / self.motion_effective_lengths.float().clamp(min=1)
        progress = self._motion_sampling_progress()
        
        sorted_indices = torch.argsort(self.motion_avg_survival_time, descending=False)  # 从低到高
        top_k = min(100, len(sorted_indices))

        def _fmt_time(seconds: float) -> str:
            if seconds < 60:
                return f"{seconds:.1f}s"
            if seconds < 3600:
                return f"{seconds / 60:.1f}min"
            hours = int(seconds // 3600)
            minutes = (seconds % 3600) / 60
            return f"{hours}h{minutes:.1f}min"

        total_seconds = self.motion_lengths.sum().item() * self.sim_dt
        tracking_line = ""
        if self._tracking_sampling_enabled:
            observed = self.motion_tracking_steps >= self.cfg.tracking_min_steps
            if torch.any(observed):
                observed_error = self.motion_avg_tracking_error[observed]
                tracking_line = (
                    f"  tracking_error: mean={observed_error.mean().item():.3f}m "
                    f"max={observed_error.max().item():.3f}m ({int(observed.sum())} clips)\n"
                )
        header = (
            f"[MotionStats @ step {self._motion_metrics_step}] "
            f"ramp_progress={progress:.2%}\n"
            f"  total_time: {_fmt_time(total_seconds)}\n"
            f"{tracking_line}"
        )
        print(header)
        # 打印表头
        print(f"{'#':<3} {'File':<50} {'Dur':<10} {'Surv':<8} {'Time':<12} {'Err':<8} {'Prob':<8}")
        print("-" * 104)
        for rank, idx in enumerate(sorted_indices[:top_k]):
            i = int(idx.item())
            ratio = survival_ratio[i].item()
            prob = self.adaptive_weights[i].item()
            eff_len = self.motion_effective_lengths[i].item()
            file_duration_s = self.motion_lengths[i].item() * self.sim_dt
            duration_str = _fmt_time(file_duration_s)
            p = Path(self.motion_files[i])
            motion_name = p.stem
            # 截断过长的文件名
            if len(motion_name) > 48:
                motion_name = motion_name[:45] + "..."
            if self._tracking_sampling_enabled and self.motion_tracking_steps[i] >= self.cfg.tracking_min_steps:
                err_str = f"{self.motion_avg_tracking_error[i].item():>6.3f}"
            else:
                err_str = f"{'-':>6}"
            print(
                f"{rank + 1:<3} {motion_name:<50} {duration_str:<10} "
                f"{ratio:>6.1%} "
                f"{self.motion_avg_survival_time[i].item():>5.0f}/{eff_len:>5.0f} "
                f"{err_str} "
                f"{prob:>6.2%} "
            )

    @optional_output
    def _save_sampling_stats_csv(self) -> None:
        """把每条 clip 以及它每个 bin 的采样、存活和跟踪误差写成一份快照 CSV。"""
        if self.cfg.play_mode or not self._is_main_process():
            return
        log_dir = getattr(self._env.cfg, "log_dir", None) or os.getcwd()
        out_dir = os.path.join(log_dir, "sampling_stats")
        os.makedirs(out_dir, exist_ok=True)
        step = int(self._motion_metrics_step)
        path = os.path.join(out_dir, f"step_{step:08d}.csv")

        terms = self._clip_sampling_terms()
        all_idx = torch.arange(self.num_motions, device=self.device)
        bin_prob, bin_fail_rate, bin_mult = self._bin_sampling_detail(all_idx)

        def _np(t: torch.Tensor) -> np.ndarray:
            return t.detach().float().cpu().numpy()

        duration_s = _np(self.motion_lengths.float() * self.sim_dt)
        n_bins = self.bin_counts.detach().cpu().numpy()
        success = _np(terms["survival_ratio"])
        survival_steps = _np(self.motion_avg_survival_time)
        effective_steps = _np(self.motion_effective_lengths.float())
        if self._tracking_sampling_enabled:
            tracking_error = _np(self.motion_avg_tracking_error)
            tracking_steps = _np(self.motion_tracking_steps)
            bin_tracking_error = _np(self.bin_tracking_error)
            bin_tracking_steps = _np(self.bin_tracking_steps)
        else:
            tracking_error = np.zeros(self.num_motions, dtype=np.float32)
            tracking_steps = np.zeros(self.num_motions, dtype=np.float32)
            bin_tracking_error = np.zeros((self.num_motions, self.max_bin_count), dtype=np.float32)
            bin_tracking_steps = np.zeros((self.num_motions, self.max_bin_count), dtype=np.float32)
        assigned = _np(self.motion_assigned_counts)
        assigned_total = float(assigned.sum())
        assigned_share = assigned / assigned_total if assigned_total > 0 else np.zeros_like(assigned)
        target = _np(terms["weights"])
        difficulty = _np(terms["difficulty"])
        difficulty_mult = _np(terms["difficulty_mult"])
        p_uniform = _np(terms["prob_uniform"])
        starts = _np(self.bin_start_counts)
        fail_ema = _np(self.bin_failed_counts)
        visit_ema = _np(self.bin_total_counts)
        bin_prob_np = _np(bin_prob)
        bin_fail_np = _np(bin_fail_rate)
        bin_mult_np = _np(bin_mult)
        sample_end = _np(self.motion_sample_counts)
        fail_count = _np(self.motion_fail_counts)
        ramp = float(terms["progress"])
        reference = float(terms["difficulty_reference"])
        w_uniform = float(terms["w_uniform"])

        header = [
            "step",
            "clip_index",
            "file",
            "duration_s",
            "n_bins",
            "success_rate",
            "survival_steps",
            "effective_steps",
            "tracking_error_m",
            "tracking_steps",
            "assigned_count",
            "assigned_share",
            "target_prob",
            "difficulty",
            "difficulty_mult",
            "difficulty_reference",
            "p_uniform",
            "ramp_progress",
            "w_uniform",
            "sample_end_count",
            "fail_count",
        ]
        for b in range(self.max_bin_count):
            header.extend(
                [
                    f"bin{b}_start_count",
                    f"bin{b}_start_share",
                    f"bin{b}_target_prob",
                    f"bin{b}_difficulty_mult",
                    f"bin{b}_tracking_error_m",
                    f"bin{b}_tracking_steps",
                    f"bin{b}_fail_ema",
                    f"bin{b}_visit_ema",
                    f"bin{b}_fail_rate",
                ]
            )

        def _num(v: float) -> str:
            return f"{float(v):.6g}"

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for i in range(self.num_motions):
                n = int(n_bins[i])
                start_row = starts[i, :n]
                start_sum = float(start_row.sum())
                row = [
                    step,
                    i,
                    self.motion_files[i],
                    _num(duration_s[i]),
                    n,
                    _num(success[i]),
                    _num(survival_steps[i]),
                    _num(effective_steps[i]),
                    _num(tracking_error[i]) if tracking_steps[i] > 0 else "",
                    _num(tracking_steps[i]),
                    int(assigned[i]),
                    _num(assigned_share[i]),
                    _num(target[i]),
                    _num(difficulty[i]) if tracking_steps[i] > 0 else "",
                    _num(difficulty_mult[i]),
                    _num(reference),
                    _num(p_uniform[i]),
                    _num(ramp),
                    _num(w_uniform),
                    int(sample_end[i]),
                    int(fail_count[i]),
                ]
                for b in range(self.max_bin_count):
                    if b >= n:
                        row.extend([""] * 9)
                        continue
                    share = start_row[b] / start_sum if start_sum > 0 else 0.0
                    visit = float(visit_ema[i, b])
                    row.extend(
                        [
                            int(start_row[b]),
                            _num(share),
                            _num(bin_prob_np[i, b]),
                            _num(bin_mult_np[i, b]),
                            _num(bin_tracking_error[i, b]) if bin_tracking_steps[i, b] > 0 else "",
                            _num(bin_tracking_steps[i, b]),
                            _num(fail_ema[i, b]),
                            _num(visit),
                            _num(bin_fail_np[i, b]) if visit > 0 else "",
                        ]
                    )
                writer.writerow(row)
        latest = os.path.join(out_dir, "latest.csv")
        with open(path, "rb") as src, open(latest, "wb") as dst:
            dst.write(src.read())
        print(f"[SamplingCSV] {path}")

    def _is_main_process(self) -> bool:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True

    def _difficulty_multiplier(
        self, error: torch.Tensor, fail_rate: torch.Tensor, reliable: torch.Tensor, reference: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """难度 = 误差 + fail_weight × 失败率；倍数 = (难度 / 参考值)^power，夹在 [min_mult, max_mult]。

        ``reliable`` 在 0~1 之间，样本不足的条目按比例退回 1 倍。clip 级和 bin 级共用，
        这样「10 cm 比 5 cm 多采几倍」在两级上的含义一致。返回 (难度, 倍数)。
        """
        difficulty = error + float(self.cfg.difficulty_fail_weight) * fail_rate
        ratio = difficulty / reference.clamp(min=1e-6)
        mult = ratio.clamp(min=1e-6) ** float(self.cfg.difficulty_power)
        mult = mult.clamp(float(self.cfg.difficulty_min_mult), float(self.cfg.difficulty_max_mult))
        mult = 1.0 + reliable * (mult - 1.0)
        return difficulty, mult

    def _clip_sampling_terms(self) -> dict:
        """重算当前 clip 采样公式的各项，不抽样、不改计数。和 ``_assign_motion`` 用同一套式子。

        权重 = 时长先验 × 难度倍数。难度 = 跟踪误差 + fail_weight × 失败率，
        倍数 = (难度 / 全体中位数)^power，夹在 [min_mult, max_mult]。
        10 cm 误差相对 5 cm 的中位数、power=2 时多采 4 倍，而不是旧算式里按条数或按「高出均值」分配。
        warmup/ramp 期间按进度从纯时长过渡过来，并始终留 uniform_floor 的纯时长底数。
        """
        num_bins = self.num_motions
        survival_ratio = self.motion_avg_survival_time / self.motion_effective_lengths.float().clamp(min=1)
        survival_ratio = survival_ratio.clamp(0, 1)
        fail_rates = 1 - survival_ratio
        prob_uniform = self.motion_sample_weights
        progress = self._motion_sampling_progress()

        if self._tracking_sampling_enabled:
            error = self.motion_avg_tracking_error
            observed = self.motion_tracking_steps >= self.cfg.tracking_min_steps
            num_observed = observed.sum()
            has_observed = num_observed > 0
            difficulty_all = error + float(self.cfg.difficulty_fail_weight) * fail_rates
            observed_vals = torch.where(observed, difficulty_all, torch.full_like(difficulty_all, float("nan")))
            reference = torch.nanmedian(observed_vals)
            reference = torch.where(has_observed, reference, torch.ones_like(reference))
            observed_mean = (error * observed).sum() / num_observed.clamp(min=1)
            observed_max = torch.where(observed, error, torch.zeros_like(error)).max()
            observed_mean = torch.where(has_observed, observed_mean, torch.zeros_like(observed_mean))
            observed_max = torch.where(has_observed, observed_max, torch.zeros_like(observed_max))
            difficulty, mult = self._difficulty_multiplier(error, fail_rates, observed.float(), reference)
        else:
            difficulty = torch.zeros(num_bins, device=self.device)
            mult = torch.ones(num_bins, device=self.device)
            reference = torch.ones((), device=self.device)
            observed_mean = torch.zeros((), device=self.device)
            observed_max = torch.zeros((), device=self.device)

        adaptive = prob_uniform * mult
        adaptive_sum = adaptive.sum()
        adaptive = torch.where(adaptive_sum > 0, adaptive / adaptive_sum.clamp(min=1e-12), prob_uniform)
        w_uniform = max(float(self.cfg.sampling_uniform_floor), 1.0 - progress)
        weights = (1.0 - w_uniform) * adaptive + w_uniform * prob_uniform
        weights = weights / weights.sum().clamp(min=1e-12)
        # Opt-in unified YAML for v0: load every selected motion, then apply the
        # same configured group shares. Legacy directory/YAML inputs are unchanged.
        if getattr(self, "_indexed_sampling_weights", None) is not None:
            weights = self._indexed_sampling_weights.apply(weights)
        return {
            "survival_ratio": survival_ratio,
            "prob_uniform": prob_uniform,
            "difficulty": difficulty,
            "difficulty_mult": mult,
            "difficulty_reference": reference,
            "weights": weights,
            "progress": progress,
            "w_uniform": w_uniform,
            "observed_mean": observed_mean,
            "observed_max": observed_max,
        }

    def _update_bin_failed_counts(self, env_ids: torch.Tensor):
        """用终止前的 motion/time_steps 更新失败 bin 统计和存活时间（在 _assign_motion 之前调用）。

        所有 env 一次性按 clip 聚合（index_add），每条 clip 每次调用只做一次 EMA，与逐 clip 循环等价，
        但不需要 torch.unique / 布尔索引 / .item()，没有 GPU 同步。
        Warmup 期间跳过失败统计更新，避免冷启动偏差（训练初期几乎所有都失败）。
        """
        if len(env_ids) == 0:
            return
        motion_idxs = self.motion_indices[env_ids]
        ones = torch.ones(len(env_ids), device=self.device)
        alpha = self.cfg.motion_metrics_alpha

        # 更新采样次数（始终更新）
        self.motion_sample_counts.index_add_(0, motion_idxs, ones.to(self.motion_sample_counts.dtype))

        bin_count = self.bin_counts[motion_idxs]
        motion_length = self.motion_lengths[motion_idxs]
        time_steps_sel = self.time_steps[env_ids]
        start_steps_sel = self.start_time_steps[env_ids]

        # 更新平均存活时间（滑动平均）：存活时间 = 当前时间步 - 起始时间步
        survival_time = (time_steps_sel - start_steps_sel).float()
        # 从 clip 中间起步时最多只能走 motion_length - start 步（也不超过 timeout）。
        # 按「本次可达长度」归一化，否则没摔倒的晚起点 episode 也会被算成低存活率，
        # 让 P_fail 偏向「常被抽到晚起点」的 clip。
        achievable = (motion_length - start_steps_sel).clamp(min=1).float().clamp(max=self.max_episode_steps)
        survival_ratio_ep = (survival_time / achievable).clamp(0.0, 1.0)
        ratio_sum = torch.zeros(self.num_motions, device=self.device).index_add_(0, motion_idxs, survival_ratio_ep)
        ratio_n = torch.zeros(self.num_motions, device=self.device).index_add_(0, motion_idxs, ones)
        avg_survival = ratio_sum / ratio_n.clamp(min=1.0) * self.motion_effective_lengths.float()
        self.motion_avg_survival_time = torch.where(
            ratio_n > 0,
            alpha * avg_survival + (1 - alpha) * self.motion_avg_survival_time,
            self.motion_avg_survival_time,
        )

        episode_failed = self._env.termination_manager.terminated[env_ids]
        self._flush_tracking_error(env_ids, motion_idxs, ~episode_failed)

        # Warmup 期间跳过失败统计，避免冷启动偏差
        if self._in_motion_sampling_warmup():
            return

        motion_length_c = motion_length.clamp(min=1)
        last_bin = bin_count - 1
        end_bin = torch.minimum((time_steps_sel * bin_count) // motion_length_c, last_bin).clamp(min=0)
        start_bin = torch.minimum(
            (self._episode_start_frames[env_ids] * bin_count) // motion_length_c, last_bin
        ).clamp(min=0)
        # 本段走过的每个 bin 都记一次访问，失败只记在结束的那个 bin，
        # 这样 failed / total 才是「走到这个 bin 后摔倒」的条件概率。
        bin_ids = torch.arange(self.max_bin_count, device=self.device)
        visited = (bin_ids[None, :] >= start_bin[:, None]) & (bin_ids[None, :] <= end_bin[:, None])
        # 累加而不是整行覆盖：同一 step 里 reset() 与 clip wrap 都可能再进这里。
        self._current_bin_total.index_add_(0, motion_idxs, visited.float())

        failed = episode_failed.float()
        self.motion_fail_counts.index_add_(0, motion_idxs, failed.to(self.motion_fail_counts.dtype))
        self._current_bin_failed.view(-1).index_add_(0, motion_idxs * self.max_bin_count + end_bin, failed)

    def _bin_sampling_detail(
        self, motion_idxs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """给出这些 clip 当前的 bin 采样概率、失败率和难度倍数。抽样和 CSV 共用这一套式子。

        bin 内用和 clip 级一样的式子：难度 = bin 误差 + fail_weight × bin 失败率，
        倍数 = (难度 / 本条 clip 可靠 bin 的均值)^power。再经过前移核、hard-fail 衰减和上下限裁剪。
        """
        bin_count = self.bin_counts[motion_idxs]
        bin_count_f = bin_count.float()
        bin_ids = torch.arange(self.max_bin_count, device=self.device)
        valid = bin_ids[None, :] < bin_count[:, None]
        valid_f = valid.float()
        bin_failed_count = self.bin_failed_counts[motion_idxs]
        bin_total_count = self.bin_total_counts[motion_idxs]
        bin_fail_rate = bin_failed_count / bin_total_count.clamp(min=1e-6)
        fail_reliability = (
            bin_total_count / max(self.cfg.adaptive_bin_min_count_for_full_weight, 1e-12)
        ).clamp(0.0, 1.0)
        effective_failed = bin_fail_rate * fail_reliability
        if self._tracking_sampling_enabled:
            bin_error = self.bin_tracking_error[motion_idxs]
            bin_steps = self.bin_tracking_steps[motion_idxs]
            reliable = (bin_steps / max(self.cfg.tracking_bin_min_steps, 1e-12)).clamp(0.0, 1.0) * valid_f
            difficulty = bin_error + float(self.cfg.difficulty_fail_weight) * effective_failed
            reliable_sum = reliable.sum(dim=1, keepdim=True)
            reference = (difficulty * reliable).sum(dim=1, keepdim=True) / reliable_sum.clamp(min=1e-12)
            reference = torch.where(reliable_sum > 0, reference, torch.ones_like(reference))
            _, mult = self._difficulty_multiplier(bin_error, effective_failed, reliable, reference)
        else:
            mult = 1.0 + effective_failed * (float(self.cfg.difficulty_max_mult) - 1.0)
        raw = (mult + self.cfg.adaptive_uniform_ratio) * valid_f / bin_count_f[:, None]
        last_bin = (bin_count - 1)[:, None]
        sampling_probabilities = torch.zeros_like(raw)
        for k in range(self.cfg.adaptive_kernel_size):
            idx = torch.minimum(bin_ids[None, :] + k, last_bin)
            sampling_probabilities += self.kernel[k] * raw.gather(1, idx)
        hard_bin_mask = (
            (bin_total_count >= self.cfg.adaptive_bin_hard_fail_min_count)
            & (bin_fail_rate >= self.cfg.adaptive_bin_hard_fail_threshold)
            & valid
        )
        sampling_probabilities = torch.where(
            hard_bin_mask, sampling_probabilities * self.cfg.adaptive_bin_hard_fail_attenuation, sampling_probabilities
        )
        sampling_probabilities = torch.where(valid, sampling_probabilities, torch.zeros_like(sampling_probabilities))
        uniform_prob = 1.0 / bin_count_f[:, None]
        max_p = self.cfg.adaptive_bin_max_uniform_mult * uniform_prob
        min_p = torch.where(
            hard_bin_mask,
            self.cfg.adaptive_bin_hard_min_uniform_mult * uniform_prob,
            self.cfg.adaptive_bin_min_uniform_mult * uniform_prob,
        )
        for _ in range(20):
            s = sampling_probabilities.sum(dim=1, keepdim=True)
            sampling_probabilities = torch.where(s > 0, sampling_probabilities / s.clamp(min=1e-12), valid_f)
            sampling_probabilities = torch.maximum(torch.minimum(sampling_probabilities, max_p), min_p) * valid_f
        sampling_probabilities = sampling_probabilities / sampling_probabilities.sum(dim=1, keepdim=True)
        return sampling_probabilities, bin_fail_rate * valid_f, mult * valid_f

    def _adaptive_sampling(self, env_ids: torch.Tensor):
        """基于已更新的失败统计，为 env_ids 采样新的时间步（在 _assign_motion 之后调用）。

        每个 env 取自己 clip 的那一行 bin 统计，补齐到 max_bin_count 后整批计算概率并抽样；
        超出该 clip bin_count 的列概率为 0。没有逐 clip 循环，也没有 GPU 同步。
        """
        if len(env_ids) == 0:
            return

        if self.cfg.play_mode:
            self.time_steps[env_ids] = 0
            return

        motion_idxs = self.motion_indices[env_ids]
        bin_count = self.bin_counts[motion_idxs]
        bin_count_f = bin_count.float()
        motion_length = self.motion_lengths[motion_idxs]
        sampling_probabilities, _, _ = self._bin_sampling_detail(motion_idxs)
        sampled_bins = torch.multinomial(sampling_probabilities, 1).squeeze(1)
        # 取 bin 左端点并向上取整，保证 (t * bin_count) // motion_length == bin，
        # 与 _update_bin_failed_counts 的 bin 换算一致；否则左端点会落进前一个 bin。
        new_steps = torch.minimum((sampled_bins * motion_length + bin_count - 1) // bin_count, motion_length - 1)
        if self.cfg.adaptive_random_start_within_bin:
            upper = ((sampled_bins + 1) * motion_length + bin_count - 1) // bin_count
            width = (upper - new_steps).clamp(min=1)
            new_steps = new_steps + (torch.rand(len(env_ids), device=self.device) * width).long()
        if self.cfg.adaptive_short_motion_from_start:
            new_steps = torch.where(motion_length < self.max_episode_steps, torch.zeros_like(new_steps), new_steps)
        self.time_steps[env_ids] = new_steps
        start_bin = torch.minimum(
            (new_steps * bin_count) // motion_length.clamp(min=1), bin_count - 1
        ).clamp(min=0)
        self.bin_start_counts.view(-1).index_add_(
            0, motion_idxs * self.max_bin_count + start_bin, torch.ones(len(env_ids), device=self.device)
        )

        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum(dim=1)
        H_norm = torch.where(bin_count > 1, H / bin_count_f.log().clamp(min=1e-12), torch.zeros_like(H))
        pmax, imax = sampling_probabilities.max(dim=1)
        self.metrics["sampling_entropy"][env_ids] = H_norm
        self.metrics["sampling_top1_prob"][env_ids] = pmax
        self.metrics["sampling_top1_bin"][env_ids] = imax.float() / bin_count_f

    def _resample_command(self, env_ids):
        # 注意：本方法既在 _update_command 里被调用，也会被基类 CommandTerm.reset()
        # → _resample() 在 episode 终止/重置时调用，因此必须自包含：刷新缓存 + 写 sim。
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(list(env_ids), device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        # 先用终止前的 motion/time_steps 更新失败统计
        self._update_bin_failed_counts(env_ids)
        # 重新分配 motion（会重置 time_steps 为 0）
        self._assign_motion(env_ids)
        # 基于更新后的失败统计采样新时间步
        self._adaptive_sampling(env_ids)
        # 记录新 episode 的起始时间步
        self.start_time_steps[env_ids] = self.time_steps[env_ids].clone()
        if self.cfg.play_mode:
            self.start_time_steps[env_ids] = 0
        self._episode_start_frames[env_ids] = self.start_time_steps[env_ids]
        self._resample_normal_command(env_ids)

    def _lift_cached_bodies_above_ground(self, env_ids: torch.Tensor | None = None) -> None:
        """把缓存的参考刚体抬到地面以上，避免策略去跟踪插地的姿态。"""
        clearance = float(self.cfg.spawn_ground_clearance)
        if clearance <= 0.0:
            return
        if env_ids is None:
            min_z = self._cached_body_pos_w[..., 2].amin(dim=-1)
            dz = (self._env_origins[:, 2] + clearance - min_z).clamp(min=0.0)
            self._cached_body_pos_w[..., 2] += dz[:, None]
            return
        min_z = self._cached_body_pos_w[env_ids, :, 2].amin(dim=-1)
        dz = (self._env_origins[env_ids, 2] + clearance - min_z).clamp(min=0.0)
        self._cached_body_pos_w[env_ids, :, 2] += dz[:, None]

    def _pose_ground_lift(self, env_ids: torch.Tensor, root_pos: torch.Tensor, root_ori: torch.Tensor) -> torch.Tensor:
        """根姿态扰动后，返回让最低刚体回到离地间隙所需的 z 抬升。"""
        clearance = float(self.cfg.spawn_ground_clearance)
        if clearance <= 0.0 or env_ids.numel() == 0:
            return torch.zeros(env_ids.shape[0], device=self.device)
        motion_pos = self.body_pos_w[env_ids]
        n_bodies = motion_pos.shape[1]
        offset = quat_apply(
            quat_inv(self.body_quat_w[env_ids, 0])[:, None, :].expand(-1, n_bodies, -1),
            motion_pos - motion_pos[:, 0:1, :],
        )
        pred = root_pos[env_ids, None, :] + quat_apply(
            root_ori[env_ids, None, :].expand(-1, n_bodies, -1), offset
        )
        min_z = pred[..., 2].amin(dim=-1)
        return (self._env_origins[env_ids, 2] + clearance - min_z).clamp(min=0.0)

    def _resample_normal_command(self, env_ids: torch.Tensor):

        """Resample command with motion randomization for normal environments."""
        # 刷新指定环境的缓存，确保使用新采样的运动数据（reset 路径依赖此刷新）
        self._refresh_motion_cache(env_ids)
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
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits.torch[env_ids][:, self.reference_joint_ids]
        joint_pos[env_ids] = torch.clip(
            joint_pos[env_ids], soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1]
        )
        # 姿态噪声会把脚或手再压进地面。按扰动后的刚体位置补一次抬升，并同步参考轨迹。
        dz = self._pose_ground_lift(env_ids, root_pos, root_ori)
        root_pos[env_ids, 2] += dz
        self._cached_body_pos_w[env_ids, :, 2] += dz[:, None]
        # Motion data covers only driven joints. Reset every other coordinate to
        # its relaxed position instead of leaving passive springs from the old episode.
        position = self.robot.data.default_joint_pos.torch[env_ids].clone()
        velocity = torch.zeros_like(position)
        position[:, self.reference_joint_ids] = joint_pos[env_ids]
        velocity[:, self.reference_joint_ids] = joint_vel[env_ids]
        self.robot.write_joint_state_to_sim(position, velocity, env_ids=env_ids)
        self.robot.write_root_state_to_sim(
            torch.cat([root_pos[env_ids], root_ori[env_ids], root_lin_vel[env_ids], root_ang_vel[env_ids]], dim=-1),
            env_ids=env_ids,
        )
    
    def _update_command(self):
        self._global_sim_step += 1
        # 频率抖动：有概率对 time_steps 施加随机偏移，模拟不稳定采样；带 cooldown 避免同一 env 短时间内重复
        if (not self.cfg.play_mode) and self.cfg.motion_freq_jitter_prob > 0:
            rand = torch.rand(self.num_envs, device=self.device)
            # 冷却：距上次 jitter 已过 cooldown 秒的 env 才有资格被采样
            cooldown_steps = max(1, int(round(self.cfg.motion_freq_jitter_cooldown_s / max(self.sim_dt, 1e-9))))
            steps_since_jitter = self._global_sim_step - self._last_jitter_global_step
            eligible_mask = steps_since_jitter >= cooldown_steps
            jitter_mask = (rand < self.cfg.motion_freq_jitter_prob) & eligible_mask
            # 全向量化，避免 .item() 引发的每步 GPU 同步
            jitter_time = int(25 * self._motion_sampling_progress())
            jitter_full = torch.randint(0, jitter_time + 1, (self.num_envs,), device=self.device, dtype=torch.long)
            jitter = torch.where(jitter_mask, jitter_full, torch.zeros_like(jitter_full))
            self._last_jitter_global_step[jitter_mask] = self._global_sim_step
            self.time_steps += 1 + jitter
            self.start_time_steps += jitter
        else:
            self.time_steps += 1
        
        motion_lengths = self.motion_lengths[self.motion_indices]
        env_ids = torch.where(self.time_steps >= motion_lengths)[0]
        # _resample_command 内部已刷新 env_ids 并写 sim；这里再做全量刷新覆盖未过期 env 的时间步推进
        self._resample_command(env_ids)
        self._refresh_motion_cache()

        self._refresh_relative_body_poses()

        # 带遗忘的累计计数：只有这一步结算过的 clip 乘 (1-α)，新计数按原值加入，
        # 计数单位是「次」，与 adaptive_bin_min_count_for_full_weight 等门槛同量级。
        alpha = self.cfg.adaptive_alpha
        updated = (self._current_bin_total.any(dim=1) | self._current_bin_failed.any(dim=1)).unsqueeze(1)
        decay = torch.where(updated, 1.0 - alpha, 1.0)
        self.bin_failed_counts.mul_(decay).add_(self._current_bin_failed)
        self.bin_total_counts.mul_(decay).add_(self._current_bin_total)
        self._current_bin_failed.zero_()
        self._current_bin_total.zero_()

    def _refresh_relative_body_poses(self, env_ids=None):
        """Refresh reward/termination references without advancing motion time."""
        rows = slice(None) if env_ids is None else env_ids
        nb = self._num_bodies
        anchor_pos = self.anchor_pos_w[rows, None, :].expand(-1, nb, -1)
        anchor_quat = self.anchor_quat_w[rows, None, :].expand(-1, nb, -1)
        robot_pos = self.robot_anchor_pos_w[rows, None, :].expand(-1, nb, -1)
        robot_quat = self.robot_anchor_quat_w[rows, None, :].expand(-1, nb, -1)
        delta_pos = torch.cat((robot_pos[..., :2], anchor_pos[..., 2:3]), dim=-1)
        delta_ori = yaw_quat(quat_mul(robot_quat, quat_inv(anchor_quat)))
        self._delta_pos_w[rows] = delta_pos
        self.body_quat_relative_w[rows] = quat_mul(delta_ori, self.body_quat_w[rows])
        self.body_pos_relative_w[rows] = delta_pos + quat_apply(delta_ori, self.body_pos_w[rows] - anchor_pos)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                from isaaclab.markers import VisualizationMarkers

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
    reference_joint_names: tuple[str, ...] | None = None

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}
    # 跟踪刚体连杆原点离地的最低高度（米）。动作帧和复位姿态噪声都不得低于它，
    # 用来挡住脚底碰撞体插地后被接触力弹飞。0 表示关闭。
    spawn_ground_clearance: float = 0.05

    joint_position_range: tuple[float, float] = (-0.52, 0.52)

    adaptive_kernel_size: int = 3
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    # 某条 clip 在一个 step 里有结算时，其旧计数乘一次 (1-α)，再加上这一步的新计数。
    # 同一步多个 env 结算同一 clip 只衰减一次，所以遗忘视野按「有结算的 step 数」算，不是按 episode 数。
    adaptive_alpha: float = 0.001
    # v0 keeps bin starts; v1 enables a uniform integer frame inside the selected bin.
    adaptive_random_start_within_bin: bool = False
    # 访问次数低于该值的 bin，失败率会按比例降权（防止少量偶发失败放大）。
    adaptive_bin_min_count_for_full_weight: float = 20.0
    # 若某 bin 样本数 >= min_count 且失败率 >= threshold，则视为 hard-fail bin 并降权。
    adaptive_bin_hard_fail_min_count: float = 20.0
    adaptive_bin_hard_fail_threshold: float = 0.98
    adaptive_bin_hard_fail_attenuation: float = 0.2
    # 采样概率裁剪倍数（相对 uniform_prob=1/bin_count）。
    adaptive_bin_max_uniform_mult: float = 3.0
    adaptive_bin_min_uniform_mult: float = 0.33
    # hard-fail bin 的专用下限（通常应小于 adaptive_bin_min_uniform_mult）。
    adaptive_bin_hard_min_uniform_mult: float = 0.02
    # 自适应采样沿时间轴划分的 bin 时长（秒）。整条 motion 时长按 motion 帧数×(decimation*sim.dt) 换算为秒后，
    # bin 个数为 ceil(时长 / 该值)，至少 1 个 bin。None 表示沿用旧公式（与 sim_dt 相关的分段，约按整秒量级）。
    adaptive_bin_duration_s: float | None = 5.0
    # True 时短于一个 episode 的 clip 始终从第 0 帧开始（旧行为）；False 时也按 bin 失败率抽起始帧。
    adaptive_short_motion_from_start: bool = False

    # 频率抖动：模拟不稳定的采样频率
    motion_freq_jitter_prob: float = 0.01  # 发生抖动的概率（0=禁用）
    motion_freq_jitter_cooldown_s: float = 5.0  # 被抖动过的 env 在此秒数内不会再次被采样

    # ---- 难度采样 ----
    # clip 权重 = 时长先验 × 难度倍数，难度 = 跟踪误差(米) + difficulty_fail_weight × 失败率，
    # 倍数 = (难度 / 全体中位数)^difficulty_power，夹在 [difficulty_min_mult, difficulty_max_mult]。
    # 中位数附近的 clip 按时长采；误差是中位数 2 倍的 clip 在 power=2 时每秒多采 4 倍。
    # bin 内同一套式子，参考值换成本条 clip 可靠 bin 的均值；样本不足的 clip/bin 按比例退回 1 倍。
    # difficulty_power=0 关闭难度采样（不累计跟踪误差，退回纯时长 + bin 失败率）。
    difficulty_power: float = 2.0
    difficulty_fail_weight: float = 0.1   # 必摔(失败率 1)等价于多 0.1 m 误差
    difficulty_min_mult: float = 0.25
    difficulty_max_mult: float = 4.0
    # 始终保留这一比例的纯时长采样，防止某条 clip 概率趋近 0。
    sampling_uniform_floor: float = 0.02
    # clip 至少累计这么多 env-step 才算观测到；bin 的可靠度在这个步数上线性升到 1。
    tracking_min_steps: float = 2000.0
    tracking_bin_min_steps: float = 1000.0
    # 采样用的跟踪误差 = 相对系身体位置误差 + 该系数 × |anchor 高度误差|。
    # 相对系误差看不见「没跳起来 / 没蹲下去」，0 表示不加高度项。
    tracking_anchor_z_weight: float = 0.0
    # 单步误差上限（米）。炸飞会到几十米，不封顶时全体均值和中位数都被它抬高。0 表示不封顶。
    tracking_error_clip: float = 1.0

    # ---- Warmup + Ramp 调度 ----
    # 训练初期统计噪声大，先按时长加权采样，再在 ramp 内从纯时长线性/余弦过渡到难度加权
    # Warmup 时长（秒），0 表示不 warmup
    motion_sampling_warmup_s: float = 150
    # Ramp 时长（秒），0 表示 warmup 结束后立即使用目标权重
    motion_sampling_ramp_s: float = 1000
    # Ramp 调度类型: "linear" 或 "cosine"
    motion_sampling_schedule: str = "linear"

    # 每个运动序列统计的滑动平均系数（0-1，越大越跟踪近期）
    motion_metrics_alpha: float = 0.05

    # 多少次 _update_metrics 打印一次 motion stats（<=0 表示不打印）
    motion_metrics_log_interval: int = 200
    # 多少次 _update_metrics 把每条 clip 和每个 bin 的采样统计写成一份 CSV（<=0 表示不写）。
    # 1000 步大约每 2 分钟一份、每份约 6MB；20000 步大约每 40 分钟一份。
    sampling_stats_csv_interval: int = 20000

    # Play / 推理：每条 motion 从第 0 帧开始，不做 adaptive bin 时间采样
    play_mode: bool = False

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
