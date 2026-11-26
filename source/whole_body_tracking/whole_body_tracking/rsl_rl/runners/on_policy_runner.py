# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import csv
import math
import statistics
import time
import torch
from collections import deque

import whole_body_tracking.rsl_rl
from whole_body_tracking.rsl_rl.algorithms import PPO, AMPPPO, Distillation
from whole_body_tracking.rsl_rl.env import VecEnv, split_rsl_rl_obs
from whole_body_tracking.rsl_rl.modules import (
    ActorCritic,
    ActorCriticRecurrent,
    EmpiricalNormalization,
    SonicRobotMotionActorCritic,
    StudentTeacher,
    StudentTeacherRecurrent,
    TransformerActorCritic,
    Transformer1ActorCritic,
)
from whole_body_tracking.rsl_rl.utils import store_code_state
from whole_body_tracking.rsl_rl.utils.performance import all_finite, needs_clean_command
from whole_body_tracking.rsl_rl.utils.pool_training import EpisodeMetrics, preserve_observation_history


def _format_duration(seconds: float) -> str:
    """Format elapsed time without wrapping durations longer than one day."""
    days, remainder = divmod(max(0, int(seconds)), 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    clock = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{days}d {clock}" if days else clock


class OnPolicyRunner:
    """On-policy runner for training and evaluation."""

    def _motion_pool_command(self):
        env = getattr(self.env, "unwrapped", self.env)
        manager = getattr(env, "command_manager", None)
        if manager is not None and "motion" in manager.active_terms:
            command = manager.get_term("motion")
            if hasattr(command, "prepare_iteration"):
                return command
        return None

    def _check_finite(self, **values):
        if self.validate_finite:
            if getattr(self.alg, "batch_finite_checks", False) and all_finite(values.values()):
                return
            for name, value in values.items():
                if value is None:
                    continue
                invalid = ~torch.isfinite(value)
                if not invalid.any():
                    continue
                first = invalid.nonzero(as_tuple=False)[0].tolist()
                details = [f"first_index={first}", f"count={int(invalid.sum().item())}"]
                if len(first) >= 2 and name in {"observations", "initial_observations", "critic", "clean_command"}:
                    group = "policy" if name in {"observations", "initial_observations"} else name
                    env = getattr(self.env, "unwrapped", self.env)
                    manager = getattr(env, "observation_manager", None)
                    if manager is not None and manager.group_obs_concatenate.get(group, False):
                        offset = 0
                        for term, shape in zip(manager.active_terms[group], manager.group_obs_term_dim[group]):
                            width = math.prod(shape)
                            if offset <= first[1] < offset + width:
                                details.append(f"term={group}/{term}")
                                details.append(f"term_index={first[1] - offset}")
                                break
                            offset += width
                    command_manager = getattr(env, "command_manager", None)
                    if command_manager is not None and "motion" in command_manager.active_terms:
                        motion = command_manager.get_term("motion")
                        motion_idx = int(motion.motion_indices[first[0]].item())
                        details.append(f"motion_file={motion.motion_files[motion_idx]}")
                        details.append(f"motion_frame={int(motion.time_steps[first[0]].item())}")
                raise FloatingPointError(f"Non-finite {name}: {', '.join(details)}")

    def _sync_timing(self):
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def _synchronize_rollout_error(self, error):
        """All ranks must discard together before any rank enters PPO collectives."""
        if not self.is_distributed:
            return error
        # Collectives may write their output outside the calling inference context.
        with torch.inference_mode(False):
            failed = torch.tensor(int(error is not None), device=self.device)
            torch.distributed.all_reduce(failed, op=torch.distributed.ReduceOp.MAX)
            if not failed.item():
                return None
            errors = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(errors, str(error) if error is not None else None)
        return FloatingPointError("; ".join(f"rank {rank}: {message}" for rank, message in enumerate(errors) if message))

    @torch.inference_mode()
    def _reset_after_discard(self, env_ids=None, previous=None):
        # Simulator metrics and recurrent state may have been created during rollout.
        if env_ids is not None and env_ids.numel() == 0:
            return previous
        if env_ids is None:
            raw_obs, info = self.env.reset()
        else:
            base = self.env.unwrapped
            with preserve_observation_history(base, env_ids):
                raw_obs, info = base.reset(env_ids=env_ids)
        motion = self._motion_pool_command()
        if motion is not None and hasattr(motion, "after_external_reset"):
            motion.after_external_reset(env_ids)
        obs, extras = split_rsl_rl_obs(raw_obs, info)
        obs = obs.to(self.device)
        critic = extras["observations"].get(self.privileged_obs_type, obs).to(self.device)
        command = None
        if self.clean_command_obs_type is not None:
            command = extras["observations"][self.clean_command_obs_type].to(self.device)
        self._check_finite(reset_observations=obs, reset_critic=critic, reset_command=command)
        obs = self._normalize_without_update(self.obs_normalizer, obs)
        critic = self._normalize_without_update(self.privileged_obs_normalizer, critic)
        mask = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)
        if env_ids is not None:
            mask.zero_()
            mask[env_ids] = True
            for new, old in zip((obs, critic, command), previous):
                if new is not None:
                    new[~mask] = old[~mask]
        self.alg.policy.reset(mask)
        # Isaac keeps extras until another episode ends. Never report this
        # artificial truncation again as if it were a normal completed episode.
        info.pop("log", None)
        info.pop("episode", None)
        return obs, critic, command

    @staticmethod
    def _normalize_without_update(normalizer, value):
        # Actor normalization is Identity in Sonic. Reset/bootstrap inputs do
        # not add observations to the empirical count a second time.
        if isinstance(normalizer, EmpiricalNormalization):
            value = normalizer.normalize(value)
        return value.clamp(-50.0, 50.0)

    def _save_training_checkpoint(self, path):
        from whole_body_tracking.utils.checkpoint_transaction import save_checkpoint
        from whole_body_tracking.utils.checkpoint_paths import model_path
        from whole_body_tracking.utils.storage_safety import storage_guard
        ok = save_checkpoint(self, path)
        self._checkpoint_pending = not ok
        self._checkpoint_retry_iteration = self.current_learning_iteration + max(
            1, int(os.environ.get("GMT_STORAGE_RETRY_ITERATIONS", "5")))
        if ok:
            self._last_saved_iteration = self.current_learning_iteration
            if not self.disable_logs:
                storage_guard(self.log_dir).run("checkpoint export", lambda: self._after_checkpoint(str(model_path(path))))
        if not self.disable_logs:
            print(f"[Checkpoint] current={self.current_learning_iteration} "
                  f"last_success={getattr(self, '_last_saved_iteration', -1)} "
                  f"pending={self._checkpoint_pending}", flush=True)
        return ok

    def _after_checkpoint(self, path):
        """Optional exports, invoked only after the collective commit."""
        if getattr(self, "logger_type", "tensorboard") in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.discard_nonfinite_rollouts = bool(train_cfg.get("discard_nonfinite_rollouts", False))
        self.max_consecutive_discarded_rollouts = int(train_cfg.get("max_consecutive_discarded_rollouts", 5))
        if self.discard_nonfinite_rollouts and self.max_consecutive_discarded_rollouts < 1:
            raise ValueError("max_consecutive_discarded_rollouts must be positive")
        self.validate_finite = os.environ.get("GMT_VALIDATE_FINITE") == "1" or self.discard_nonfinite_rollouts
        self.env = env

        # check if multi-gpu is enabled
        self._configure_multi_gpu()

        # resolve training type depending on the algorithm
        if self.alg_cfg["class_name"] in ("PPO", "AMPPPO"):
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "Distillation":
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        # resolve dimensions of observations
        obs, extras = split_rsl_rl_obs(self.env.get_observations())
        num_obs = obs.shape[1]

        # resolve type of privileged observations
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        elif self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        # resolve dimensions of privileged observations
        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs

        self.clean_command_obs_type = None
        if self.training_type == "rl" and "clean_command" in extras["observations"] and needs_clean_command(self.alg_cfg):
            self.clean_command_obs_type = "clean_command"
            num_clean_command = extras["observations"]["clean_command"].shape[1]
        else:
            num_clean_command = None
        self._clean_command_log_remaining = 5
        if not self.is_distributed or self.gpu_global_rank == 0:
            if self.clean_command_obs_type is not None:
                print(
                    f"[clean_command] enabled: obs_group={self.clean_command_obs_type!r}, "
                    f"dim={num_clean_command}"
                )
            else:
                print(
                    "[clean_command] NOT found in extras['observations']; "
                    "L_recon/L_cycle will fall back to noisy policy cmd"
                )

        # evaluate the policy class
        self._command_encoder_checkpoint_path = (
            self.policy_cfg.pop("command_encoder_checkpoint_path", None) or ""
        ).strip()
        policy_class = eval(self.policy_cfg.pop("class_name"))
        policy: ActorCritic | ActorCriticRecurrent | StudentTeacher | StudentTeacherRecurrent | SonicRobotMotionActorCritic = (
            policy_class(num_obs, num_privileged_obs, self.env.num_actions, **self.policy_cfg).to(self.device)
        )

        # resolve dimension of rnd gated state
        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # PPO 不接受 symmetry_cfg；Isaac 默认算法 cfg 可能不含该键
        self.alg_cfg.pop("symmetry_cfg", None)
        # amp_cfg 仅 AMPPPO 使用；WbtRslRlPpoAlgorithmCfg 默认带 amp_cfg=None，不能直接传给 PPO
        amp_cfg = self.alg_cfg.pop("amp_cfg", None)
        alg_class_name = self.alg_cfg.pop("class_name")
        alg_class = eval(alg_class_name)
        alg_kwargs = {**self.alg_cfg, "multi_gpu_cfg": self.multi_gpu_cfg}
        if alg_class_name == "AMPPPO":
            if amp_cfg is not None and hasattr(amp_cfg, "to_dict"):
                amp_cfg = amp_cfg.to_dict()
            alg_kwargs["amp_cfg"] = amp_cfg
        self.alg: PPO | AMPPPO | Distillation = alg_class(policy, device=self.device, **alg_kwargs)
        # 给算法注入 env 引用（AMPPPO 用于构造判别器和 expert buffer；PPO 基类无操作）
        if hasattr(self.alg, "bind_env"):
            self.alg.bind_env(env)
        # 初始化异常日志（路径与 TensorBoard 日志目录一致）；每张 GPU 写各自的文件
        if log_dir is not None and hasattr(self.alg, "set_log_dir"):
            self.alg.set_log_dir(log_dir, rank=self.gpu_global_rank if self.is_distributed else 0)

        # store training configuration
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.empirical_normalization = self.cfg["empirical_normalization"]
        self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
        if self.empirical_normalization:
            # self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(
                shape=[num_privileged_obs], until=train_cfg.get("normalization_until", 1.0e8)
            ).to(
                self.device
            )
            self.privileged_obs_normalizer.defer_updates = train_cfg.get("synchronize_normalization", False)
        else:
            # self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization

        self._maybe_load_obs_normalizer_from_residual_pretrained()

        # init storage and model
        self.alg.init_storage(
            self.training_type,
            self.env.num_envs,
            self.num_steps_per_env,
            [num_obs],
            [num_privileged_obs],
            [self.env.num_actions],
            [num_clean_command] if num_clean_command is not None else None,
        )

        # Decide whether to disable logging
        # We only log from the process with rank 0 (main process)
        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [whole_body_tracking.rsl_rl.__file__]

    def maybe_load_external_command_encoder(self) -> None:
        """新训练时从 ``command_encoder_checkpoint_path`` 加载 ``robot_encoder``。

        与 ``freeze_command_encoder`` 解耦；``--resume`` 时不应调用（resume checkpoint 自带 encoder）。
        """
        path = getattr(self, "_command_encoder_checkpoint_path", "") or ""
        if not path:
            return
        policy = self.alg.policy
        if not isinstance(policy, SonicRobotMotionActorCritic):
            raise TypeError(
                "policy.command_encoder_checkpoint_path 仅适用于 SonicRobotMotionActorCritic，"
                f"当前为 {type(policy).__name__}。"
            )
        if not self.disable_logs:
            print(f"[CommandEncoder] 从外部 checkpoint 加载 robot_encoder: {path}", flush=True)
        policy.load_command_encoder_from_checkpoint(path)

    def _maybe_load_obs_normalizer_from_residual_pretrained(self) -> None:
        """残差微调时从同一预训练 .pt 恢复观测归一化。

        冻结 actor 在预训练阶段看到的是 ``EmpiricalNormalization`` 之后的 obs；新 run 若 normalizer
        从零估计，即使残差为 0，输入分布也不一致，行为会与预训练差很多（如 episode 很短）。
        """
        if not self.empirical_normalization:
            return
        path = getattr(self.alg.policy, "_actor_residual_pretrained_path", None)
        if not path or not isinstance(path, str) or not os.path.isfile(path):
            return
        try:
            loaded = torch.load(path, map_location=self.device, weights_only=False)
        except Exception as e:
            print(f"[Runner] 读取 checkpoint 以加载 obs normalizer 失败: {e}")
            return
        if not isinstance(loaded, dict) or "obs_norm_state_dict" not in loaded:
            print(
                "[Runner] 预训练 .pt 中无 obs_norm_state_dict；"
                "EmpiricalNormalization 将从零更新，冻结 actor 输入分布可能与预训练不一致。"
            )
            return
        try:
            self.obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"])
            if "privileged_obs_norm_state_dict" in loaded:
                self.privileged_obs_normalizer.load_state_dict(loaded["privileged_obs_norm_state_dict"])
            print(f"[Runner] 已从预训练 checkpoint 加载观测归一化: {path}")
        except Exception as e:
            print(
                f"[Runner] 加载 obs normalizer 失败（请确认当前 env 观测维数与预训练一致）: {e}"
            )

    def _maybe_log_clean_command_diff(
        self, obs: torch.Tensor, clean_cmd: torch.Tensor | None, tag: str
    ) -> None:
        """前若干步打印 policy 带噪 cmd 与 clean_command 的差异，确认去噪监督链路。"""
        if self.disable_logs or clean_cmd is None or self.clean_command_obs_type is None:
            return
        if self._clean_command_log_remaining <= 0:
            return
        policy = self.alg.policy
        if hasattr(policy, "proprio_history_dim") and hasattr(policy, "cmd_window_flat_dim"):
            idx = policy.proprio_history_dim
            cmd_dim = policy.cmd_window_flat_dim
            policy_cmd = obs[:, idx : idx + cmd_dim]
        else:
            policy_cmd = obs[:, -clean_cmd.shape[-1] :]
        diff = (policy_cmd - clean_cmd).abs()
        print(
            f"[clean_command][{tag}] "
            f"policy_cmd={tuple(policy_cmd.shape)} clean={tuple(clean_cmd.shape)} "
            f"|diff| mean={diff.mean().item():.6f} max={diff.max().item():.6f}"
        )
        self._clean_command_log_remaining -= 1

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from whole_body_tracking.rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from whole_body_tracking.rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "swanlab":
                from whole_body_tracking.rsl_rl.utils.swanlab_utils import SwanLabSummaryWriter

                self.writer = SwanLabSummaryWriter(log_dir=self.log_dir, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                from whole_body_tracking.utils.storage_safety import ResilientSummaryWriter, storage_guard
                self.writer = ResilientSummaryWriter(
                    lambda: SummaryWriter(log_dir=self.log_dir, flush_secs=10,
                                          purge_step=self.current_learning_iteration), storage_guard(self.log_dir))
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb', 'swanlab' or 'tensorboard'.")

        # check if teacher is loaded
        if self.training_type == "distillation" and not self.alg.policy.loaded_teacher:
            raise ValueError("Teacher model parameters not loaded. Please load a teacher model to distill.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        obs, extras = split_rsl_rl_obs(self.env.get_observations())
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        obs, privileged_obs = obs.to(self.device), privileged_obs.to(self.device)
        clean_cmd = None
        if self.clean_command_obs_type is not None:
            clean_cmd = extras["observations"][self.clean_command_obs_type].to(self.device)
        self._check_finite(initial_observations=obs, initial_critic=privileged_obs, initial_command=clean_cmd)
        obs = self._normalize_without_update(self.obs_normalizer, obs)
        privileged_obs = self._normalize_without_update(self.privileged_obs_normalizer, privileged_obs)
        obs = torch.nan_to_num(obs, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
        privileged_obs = torch.nan_to_num(
            privileged_obs, nan=0.0, posinf=50.0, neginf=-50.0
        ).clamp(-50.0, 50.0)
        self._maybe_log_clean_command_diff(obs, clean_cmd, "learn_start")
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Start training
        start_iter = self.current_learning_iteration
        if self.cfg.get("iterations_are_total", False) or os.environ.get("GMT_AUTO_RESUME", "0") == "1":
            # The DLC target is a total, not another 100k updates per restart.
            num_learning_iterations = max(0, num_learning_iterations - start_iter)
        tot_iter = start_iter + num_learning_iterations
        it = start_iter
        consecutive_discarded_rollouts = 0
        motion_pool = self._motion_pool_command()
        while it < tot_iter:
            iteration_start = time.perf_counter()
            pool_reset_count = 0
            # Remap retained clips without disturbing their simulator/recurrent
            # state; reset only rows whose reference was evicted.
            if motion_pool is not None and motion_pool.prepare_iteration(it):
                ids = getattr(motion_pool, "_pool_reset_env_ids", None)
                pool_reset_count = self.env.num_envs if ids is None else ids.numel()
                obs, privileged_obs, clean_cmd = self._reset_after_discard(
                    ids, (obs, privileged_obs, clean_cmd))
                motion_pool._pool_reset_pending = False
                rows = slice(None) if ids is None else ids
                cur_reward_sum[rows] = 0
                cur_episode_length[rows] = 0
                ep_infos.clear()
                if self.alg.rnd:
                    cur_ereward_sum[rows] = 0
                    cur_ireward_sum[rows] = 0
            pool_seconds = time.perf_counter() - iteration_start
            if self.cfg.get("normalization_freeze_after_coverage", False) and motion_pool is not None:
                # A resumed/replanned run must see a complete pass of its NEW
                # schedule before freezing, even when its iteration is large.
                first = getattr(self, "_normalization_coverage_start", 0)
                freeze_at = max(self.cfg.get("normalization_min_iterations", 4000),
                                first + motion_pool.pool_plan.coverage_epochs * motion_pool.cfg.pool_interval_iterations)
                self.privileged_obs_normalizer.update_enabled = it < freeze_at
            episode_metrics = EpisodeMetrics(self.device) if self.cfg.get("global_episode_metrics", False) else None
            self._sync_timing()
            start = time.perf_counter()
            rollout_error = None
            if self.discard_nonfinite_rollouts:
                # A rejected rollout must not change running observation statistics.
                normalizer_state = {
                    key: value.clone() for key, value in self.obs_normalizer.state_dict().items()
                }
                privileged_normalizer_state = {
                    key: value.clone() for key, value in self.privileged_obs_normalizer.state_dict().items()
                }
            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs, privileged_obs, clean_cmd)
                    if self.discard_nonfinite_rollouts:
                        try:
                            self._check_finite(actions=actions)
                        except FloatingPointError as error:
                            rollout_error = error
                            break
                    # Step the environment
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    obs, infos = split_rsl_rl_obs(obs, infos)
                    try:
                        self._check_finite(observations=obs, rewards=rewards, **infos.get("observations", {}))
                    except FloatingPointError as error:
                        if not self.discard_nonfinite_rollouts:
                            raise
                        rollout_error = error
                        break
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    raw_next_obs = obs
                    raw_next_critic = infos["observations"].get(self.privileged_obs_type, obs).to(self.device)
                    # perform normalization
                    obs = self.obs_normalizer(obs)
                    obs = torch.nan_to_num(obs, nan=0.0, posinf=50.0, neginf=-50.0).clamp(-50.0, 50.0)
                    # Record next privileged obs before updating current privileged_obs
                    if self.privileged_obs_type is not None:
                        next_privileged_obs = self.privileged_obs_normalizer(
                            infos["observations"][self.privileged_obs_type].to(self.device)
                        )
                        next_privileged_obs = torch.nan_to_num(
                            next_privileged_obs, nan=0.0, posinf=50.0, neginf=-50.0
                        ).clamp(-50.0, 50.0)
                    else:
                        next_privileged_obs = obs

                    if self.clean_command_obs_type is not None:
                        clean_cmd = infos["observations"][self.clean_command_obs_type].to(self.device)
                        self._maybe_log_clean_command_diff(obs, clean_cmd, f"iter{it}_rollout")

                    # AMP 风格奖励：基类 PPO 返回 None 不影响；AMPPPO 会算 amp 奖励并把
                    # 当前帧 policy AMP 观测写入 replay buffer
                    amp_reward = self.alg.amp_step(self.env, dones)
                    if amp_reward is not None:
                        if rewards.dim() == 1:
                            rewards = rewards + amp_reward.to(rewards.device)
                        else:
                            rewards = rewards + amp_reward.to(rewards.device).unsqueeze(-1)

                    # process the step (pass next privileged obs for auxiliary losses)
                    self.alg.process_env_step(rewards, dones, infos, next_privileged_obs)
                    # Update privileged_obs to next step for next iteration
                    privileged_obs = next_privileged_obs

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        completed = (dones > 0).nonzero(as_tuple=False).squeeze(-1)
                        if completed.numel() and "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif completed.numel() and "log" in infos:
                            ep_infos.append(infos["log"])
                        # Update rewards
                        if self.alg.rnd:
                            cur_ereward_sum += rewards.sum(dim=-1) if rewards.dim() > 1 else rewards
                            cur_ireward_sum += intrinsic_rewards  # type: ignore
                            cur_reward_sum += (rewards.sum(dim=-1) if rewards.dim() > 1 else rewards) + intrinsic_rewards
                        else:
                            cur_reward_sum += rewards
                        # Update episode length
                        cur_episode_length += 1
                        # Clear data for completed episodes
                        # -- common
                        new_ids = completed
                        if episode_metrics is not None:
                            episode_metrics.record(rewards, new_ids, cur_reward_sum, cur_episode_length,
                                                   infos.get("episode", infos.get("log", {})))
                        if new_ids.numel() > 0 and episode_metrics is None:
                            rewbuffer.extend(cur_reward_sum[new_ids].cpu().numpy().tolist())
                            lenbuffer.extend(cur_episode_length[new_ids].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0
                        # -- intrinsic and extrinsic rewards
                        if self.alg.rnd and new_ids.numel() > 0:
                            erewbuffer.extend(cur_ereward_sum[new_ids].cpu().numpy().tolist())
                            irewbuffer.extend(cur_ireward_sum[new_ids].cpu().numpy().tolist())
                            cur_ereward_sum[new_ids] = 0
                            cur_ireward_sum[new_ids] = 0

                if self.discard_nonfinite_rollouts:
                    rollout_error = self._synchronize_rollout_error(rollout_error)
                if rollout_error is None:
                    self._sync_timing()
                    stop = time.perf_counter()
                    collection_time = stop - start
                    start = stop

                    # compute returns
                    if self.training_type == "rl":
                        self.alg.compute_returns(privileged_obs)

            if rollout_error is not None:
                consecutive_discarded_rollouts += 1
                message = (
                    f"[rollout] Discarded iteration {it}, attempt {consecutive_discarded_rollouts}: "
                    f"{rollout_error}"
                )
                print(message)
                if self.log_dir is not None and not self.disable_logs:
                    from whole_body_tracking.utils.storage_safety import storage_guard, append_text
                    storage_guard(self.log_dir).run("discarded rollout log", lambda: append_text(
                        os.path.join(self.log_dir, "discarded_rollouts.log"), message + "\n"))
                if consecutive_discarded_rollouts >= self.max_consecutive_discarded_rollouts:
                    raise FloatingPointError(
                        f"Stopped after {consecutive_discarded_rollouts} consecutive discarded rollouts: {rollout_error}"
                    ) from rollout_error
                self.alg.transition.clear()
                self.alg.storage.clear()
                self.obs_normalizer.load_state_dict(normalizer_state)
                self.privileged_obs_normalizer.load_state_dict(privileged_normalizer_state)
                obs, privileged_obs, clean_cmd = self._reset_after_discard()
                ep_infos.clear()
                cur_reward_sum.zero_()
                cur_episode_length.zero_()
                if self.alg.rnd:
                    cur_ereward_sum.zero_()
                    cur_ireward_sum.zero_()
                continue
            consecutive_discarded_rollouts = 0

            # update policy
            if hasattr(self.alg, "set_learning_iteration"):
                self.alg.set_learning_iteration(it)
            loss_dict = self.alg.update()
            # AMP 判别器更新（基类返回空 dict 不影响日志）
            amp_log = self.alg.update_amp()
            if amp_log:
                loss_dict.update(amp_log)

            if self.cfg.get("synchronize_normalization", False):
                for normalizer in (self.obs_normalizer, self.privileged_obs_normalizer):
                    if isinstance(normalizer, EmpiricalNormalization):
                        normalizer.synchronize()
                # The next rollout must start under the freshly merged transform.
                obs = self._normalize_without_update(self.obs_normalizer, raw_next_obs)
                privileged_obs = self._normalize_without_update(self.privileged_obs_normalizer, raw_next_critic)
            if episode_metrics is not None and self.log_dir is not None:
                global_metrics, rewbuffer, lenbuffer = episode_metrics.reduce()
                if motion_pool is not None:
                    reset_count = torch.tensor(pool_reset_count, dtype=torch.long, device=self.device)
                    if self.is_distributed:
                        torch.distributed.all_reduce(reset_count)
                    global_metrics.update({"MotionPool/reset_envs": reset_count.item(),
                                           "MotionPool/epoch": motion_pool.pool_epoch,
                                           "MotionPool/rotation_seconds_rank0": pool_seconds,
                                           "MotionPool/iterations_since_rotation": it % motion_pool.cfg.pool_interval_iterations,
                                           "Normalization/updating": float(self.privileged_obs_normalizer.update_enabled),
                                           "Normalization/count": self.privileged_obs_normalizer.count.item()})
                    if hasattr(motion_pool, "sampling_metrics"):
                        global_metrics.update(motion_pool.sampling_metrics())
                ep_infos = [global_metrics]

            self._sync_timing()
            stop = time.perf_counter()
            learn_time = stop - start
            if self.validate_finite:
                if not all(math.isfinite(float(v)) for v in loss_dict.values()):
                    raise FloatingPointError(f"Non-finite losses: {loss_dict}")
                self._check_finite(**dict(self.alg.policy.named_parameters()))
            self.current_learning_iteration = it
            if self.log_dir is not None:
                from whole_body_tracking.utils.storage_safety import storage_guard
                # Auxiliary failures on any rank also schedule a recovery save.
                with torch.inference_mode(False):
                    pending = torch.tensor(int(storage_guard(self.log_dir).blocked or
                                               getattr(self, "_checkpoint_pending", False)),
                                           device=self.device, dtype=torch.int32)
                    if torch.distributed.is_initialized():
                        torch.distributed.all_reduce(pending, op=torch.distributed.ReduceOp.MAX)
                self._checkpoint_pending = bool(pending.item())
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
            # The sidecars are rank-local; every rank participates in this save.
            retry_save = (getattr(self, "_checkpoint_pending", False)
                          and it >= getattr(self, "_checkpoint_retry_iteration", 0))
            if self.log_dir is not None and (it % self.save_interval == 0 or retry_save):
                self._save_training_checkpoint(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                from whole_body_tracking.utils.storage_safety import storage_guard
                git_file_paths = []
                storage_guard(self.log_dir).run("git provenance", lambda: git_file_paths.extend(
                    store_code_state(self.log_dir, self.git_status_repos)))
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

            if self.log_dir is not None and not self.disable_logs:
                from whole_body_tracking.utils.storage_safety import storage_guard
                def write_timing():
                    timing_path = os.path.join(self.log_dir, "iteration_timings.csv")
                    header = not os.path.exists(timing_path)
                    with open(timing_path, "a", newline="") as stream:
                        writer = csv.writer(stream)
                        if header:
                            writer.writerow(["iteration", "num_envs", "steps_per_env", "collection_s", "learning_s", "compute_s", "wall_s"])
                        writer.writerow([it, self.env.num_envs, self.num_steps_per_env, collection_time, learn_time,
                                         collection_time + learn_time, time.perf_counter() - iteration_start])
                storage_guard(self.log_dir).run("iteration timings CSV", write_timing)

            it += 1

        # Save the final model after training
        if self.log_dir is not None and it > start_iter:
            self._save_training_checkpoint(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        # Compute the collection size
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        self.writer.add_scalar("Storage/current_iteration", locs["it"], locs["it"])
        self.writer.add_scalar("Storage/last_saved_iteration", getattr(self, "_last_saved_iteration", -1), locs["it"])
        self.writer.add_scalar("Storage/checkpoint_pending", int(getattr(self, "_checkpoint_pending", False)), locs["it"])
        # -- Episode info
        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        mean_std = self.alg.policy.action_std.mean()
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        if hasattr(self.alg, "entropy_coef"):
            self.writer.add_scalar("Loss/entropy_coef", self.alg.entropy_coef, locs["it"])

        # -- Policy
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), locs["it"])

        # -- Performance
        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        # -- Training
        if len(locs["rewbuffer"]) > 0:
            # separate logging for intrinsic and extrinsic rewards
            if self.alg.rnd:
                self.writer.add_scalar("Rnd/mean_extrinsic_reward", statistics.mean(locs["erewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/mean_intrinsic_reward", statistics.mean(locs["irewbuffer"]), locs["it"])
                self.writer.add_scalar("Rnd/weight", self.alg.rnd.weight, locs["it"])
            # everything else
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type not in {"wandb", "swanlab"}:  # Cloud loggers use integer PPO steps
                self.writer.add_scalar("Train/mean_reward/time", statistics.mean(locs["rewbuffer"]), self.tot_time)
                self.writer.add_scalar(
                    "Train/mean_episode_length/time", statistics.mean(locs["lenbuffer"]), self.tot_time
                )

        if self.logger_type == "swanlab":
            self.writer.add_scalar("Perf/elapsed_time_seconds", self.tot_time, locs["it"])
            self.writer.flush()

        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs["rewbuffer"]) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- Rewards
            if self.alg.rnd:
                log_string += (
                    f"""{'Mean extrinsic reward:':>{pad}} {statistics.mean(locs['erewbuffer']):.2f}\n"""
                    f"""{'Mean intrinsic reward:':>{pad}} {statistics.mean(locs['irewbuffer']):.2f}\n"""
                )
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                f"""{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"""
            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""

        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {_format_duration(self.tot_time)}\n"""
            f"""{'ETA:':>{pad}} {_format_duration(
                self.tot_time / (locs['it'] - locs['start_iter'] + 1)
                * (locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])
            )}\n"""
        )
        print(log_string)
        print(f"[Storage] current={locs['it']} last_saved={getattr(self, '_last_saved_iteration', -1)} "
              f"checkpoint_pending={getattr(self, '_checkpoint_pending', False)}", flush=True)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "actor_optimizer_state_dict": self.alg.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.alg.critic_optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        if getattr(self, "_initialization", None) is not None:
            saved_dict["initialization"] = self._initialization
        motion_pool = self._motion_pool_command()
        if motion_pool is not None:
            saved_dict["motion_pool"] = motion_pool.pool_checkpoint_state()
            saved_dict["normalization_coverage_start"] = getattr(self, "_normalization_coverage_start", 0)
            # v1 stores the NEXT iteration: resuming at a rotation boundary must
            # not repeat an update or delay the scheduled change of pool.
            saved_dict["iter"] = self.current_learning_iteration + 1
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()
        # -- Extra state from algorithm subclasses (e.g. AMPPPO 持久化判别器/optimizer/normalizer)
        try:
            extra = self.alg.extra_state_dict()
            if extra:
                saved_dict.update(extra)
        except Exception as e:  # 兼容旧算法实现，不阻断 save
            print(f"[Runner] alg.extra_state_dict failed: {e}")

        # save model
        from whole_body_tracking.utils.checkpoint_transaction import torch_write
        torch_write(saved_dict, path)

        if not getattr(self, "_checkpoint_staging", False):
            OnPolicyRunner._after_checkpoint(self, path)

    def initialize_from_checkpoint(self, path: str):
        """Load actor/critic and normalization, retaining new optimizer/sampler/step state."""
        from whole_body_tracking.utils.checkpoint_initialization import initialize_weights
        return initialize_weights(self, path)

    def load(self, path: str, load_optimizer: bool = True):
        from whole_body_tracking.utils.checkpoint_paths import model_path
        path = str(model_path(path))
        manifest = None
        if load_optimizer:
            from whole_body_tracking.utils.checkpoint_transaction import validate_resume_checkpoint
            from whole_body_tracking.utils.distributed import rank_zero_call
            import torch.distributed as dist
            world = dist.get_world_size() if dist.is_initialized() else 1
            # Verify the complete self-contained snapshot for manual resumes too.
            # Evaluation/exports remain able to load a standalone root model.
            manifest = rank_zero_call(lambda: validate_resume_checkpoint(path, world))
        loaded_dict = torch.load(path, map_location=self.device, weights_only=False)
        self._initialization = loaded_dict.get("initialization")
        if load_optimizer and manifest is not None and bool(manifest['sampling']) != ('motion_pool' in loaded_dict):
            raise ValueError('Checkpoint manifest sampling contract differs from the root model')
        motion_pool = self._motion_pool_command()
        pool_compatible = False
        if load_optimizer and motion_pool is not None and "motion_pool" in loaded_dict:
            pool_compatible = motion_pool.validate_pool_checkpoint(loaded_dict["motion_pool"])
        # -- Load model
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        # -- Load RND model if used
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        # -- Load observation normalizer if used
        if self.empirical_normalization:
            if resumed_training:
                # if a previous training is resumed, the actor/student normalizer is loaded for the actor/student
                # and the critic/teacher normalizer is loaded for the critic/teacher
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                # if the training is not resumed but a model is loaded, this run must be distillation training following
                # an rl training. Thus the actor normalizer is loaded for the teacher model. The student's normalizer
                # is not loaded, as the observation space could differ from the previous rl training.
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        # -- load optimizer if used
        if load_optimizer and resumed_training:
            # -- algorithm optimizers (actor + critic)
            if "actor_optimizer_state_dict" in loaded_dict and "critic_optimizer_state_dict" in loaded_dict:
                self.alg.actor_optimizer.load_state_dict(loaded_dict["actor_optimizer_state_dict"])
                self.alg.critic_optimizer.load_state_dict(loaded_dict["critic_optimizer_state_dict"])
                # Adaptive LR updates use these scalars, not just the optimizer's
                # loaded param_groups. Keep the first resumed update continuous.
                self.alg.learning_rate = self.alg.actor_optimizer.param_groups[0]["lr"]
                self.alg.critic_learning_rate = self.alg.critic_optimizer.param_groups[0]["lr"]
            elif "optimizer_state_dict" in loaded_dict :
                if hasattr(self.alg, "optimizer"):
                    self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
                else:
                    # A single legacy optimizer cannot be split into actor/critic
                    # optimizers without a separate parameter-mapping migration.
                    print("[Resume] Warning: legacy single optimizer cannot be loaded into separate actor/critic optimizers; retaining freshly initialized optimizers.")
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
        # -- Extra state from algorithm subclasses (AMPPPO 判别器/optimizer/normalizer 等)
        try:
            self.alg.load_extra_state_dict(loaded_dict)
        except Exception as e:
            print(f"[Runner] alg.load_extra_state_dict failed: {e}")
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
            self._last_saved_iteration = self.current_learning_iteration - int(motion_pool is not None)
            self._checkpoint_pending = False
            if load_optimizer and motion_pool is not None:
                from whole_body_tracking.utils.distributed import all_rank_call
                if pool_compatible:
                    from whole_body_tracking.utils.checkpoint_transaction import read_sampling_checkpoint
                    def load_sampling():
                        state = read_sampling_checkpoint(path, motion_pool.pool_rank, manifest)
                        motion_pool.restore_sampling_checkpoint(state)
                    all_rank_call(load_sampling)
                    print("[MotionPool] Restored verified compressed per-rank sampling state", flush=True)
                if not pool_compatible and getattr(motion_pool, "_native_enabled", False):
                    all_rank_call(motion_pool.rebuild_sampling_state)
                self._normalization_coverage_start = (loaded_dict.get("normalization_coverage_start", 0)
                                                      if pool_compatible else self.current_learning_iteration)
                motion_pool.mark_resumed()
            resume_step = int(self.current_learning_iteration * self.num_steps_per_env)
            # 同步 env.common_step_counter，确保 Curriculum/Event 的 step 计数在 resume 后连续
            try:
                env = getattr(self.env, "unwrapped", self.env)
                if hasattr(env, "common_step_counter"):
                    counter = getattr(env, "common_step_counter")
                    if isinstance(counter, torch.Tensor):
                        counter.fill_(resume_step)
                    else:
                        setattr(env, "common_step_counter", resume_step)
                    if not self.disable_logs:
                        print(f"[Resume] set env.common_step_counter = {resume_step}")
            except (AttributeError, KeyError, TypeError) as e:
                if not self.disable_logs:
                    print(f"[Resume] skip set common_step_counter: {e}")

            # 同步 MotionCommand._global_sim_step，使 warmup/ramp/curriculum 调度正确
            try:
                env = getattr(self.env, "unwrapped", self.env)
                if hasattr(env, "command_manager"):
                    cmd = env.command_manager.get_term("motion")
                    if hasattr(cmd, "set_global_sim_step"):
                        cmd.set_global_sim_step(resume_step)
                        if not self.disable_logs:
                            print(f"[Resume] set motion command _global_sim_step = {resume_step}")
            except (AttributeError, KeyError) as e:
                if not self.disable_logs:
                    print(f"[Resume] skip set_global_sim_step: {e}")
        if hasattr(self.alg, "reset_value_loss_guard"):
            self.alg.reset_value_loss_guard()
            print("[Resume] value_loss guard EMA reset.")
        return loaded_dict["infos"]

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.policy.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def train_mode(self):
        # -- PPO
        self.alg.policy.train()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.train()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.train()
            self.privileged_obs_normalizer.train()

    def eval_mode(self):
        # -- PPO
        self.alg.policy.eval()
        # -- RND
        if self.alg.rnd:
            self.alg.rnd.eval()
        # -- Normalization
        if self.empirical_normalization:
            self.obs_normalizer.eval()
            self.privileged_obs_normalizer.eval()

    def add_git_repo_to_log(self, repo_file_path):
        self.git_status_repos.append(repo_file_path)

    """
    Helper functions.
    """

    def _configure_multi_gpu(self):
        """Configure multi-gpu training."""
        # check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # if not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.multi_gpu_cfg = None
            return

        # get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # make a configuration dictionary
        self.multi_gpu_cfg = {
            "global_rank": self.gpu_global_rank,  # rank of the main process
            "local_rank": self.gpu_local_rank,  # rank of the current process
            "world_size": self.gpu_world_size,  # total number of processes
        }

        # check if user has device specified for local rank
        # train.py + GMT_DIST_PHYSICAL_GPUS：每进程仅一张可见 GPU，统一为 cuda:0
        if os.environ.get("GMT_DIST_ONE_VISIBLE_GPU") == "1":
            if self.device != "cuda:0":
                raise ValueError(
                    f"Device '{self.device}' expected 'cuda:0' when GMT_DIST_ONE_VISIBLE_GPU=1 "
                    f"(per-rank single physical GPU via GMT_DIST_PHYSICAL_GPUS)."
                )
        elif self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # validate multi-gpu configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # initialize torch distributed
        from whole_body_tracking.utils.distributed import initialize_distributed

        initialize_distributed(self.device)
