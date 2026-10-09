"""AMP（Adversarial Motion Priors）风格奖励工具：

- ``AMPExpertBuffer``：直接复用 ``MotionCommand`` 已加载的 ``motion_loaders``，把每条
  motion 离线拼成单帧 AMP 观测张量，再按 ``history_length`` 配对成 ``(s_t, s_{t+gap})``
  存进 GPU pool；按帧权重做 multinomial 采样得到专家 batch。
- ``AMPReplayBuffer``：FIFO 存储训练时机器人产生的策略 AMP 观测（已经是双帧拼好的形态），
  用于训练判别器。
- ``AMPObsRing``：每个 env 维护一个长度 ``history_length`` 的循环帧 buffer。每个仿真步
  ``push`` 一帧；输出取最早帧 + 最新帧拼接得到 ``2 * single_dim`` 维 AMP obs。
- ``AMPManager``：封装 ``WassersteinDiscriminator`` + normalizer + 三个 buffer，对外暴露
  ``advance_and_get_amp_obs / predict_reward / record_policy / update`` 等接口。

AMP 单帧观测组成（专家 / 策略侧严格一致）：

::

    root_lin_vel_b (3) + root_ang_vel_b (3) + root_h (1)
    + projected_gravity_b (3) + joint_pos (N) + joint_vel (N)
    = single_dim = 10 + 2 * N

双帧拼接（与 legged_lab 一致：``[s_{older}, s_{current}]``）：

::

    amp_dim = 2 * single_dim
    history_length = 2  → gap = 1   （连续两帧）
    history_length = 6  → gap = 5   （相隔 5 步）

其中 ``root`` 取 ``MotionCommand.anchor_body_name`` 对应的 body（默认与 motion 文件中
``cfg.body_names`` 一致）。``root_h`` 在策略侧扣掉 env_origins.z，使其与专家共面。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.optim as optim

from isaaclab.utils.math import quat_apply_inverse

from whole_body_tracking.rsl_rl.algorithms.wasserstein_discriminator import (
    WassersteinDiscriminator,
)
from whole_body_tracking.rsl_rl.modules.normalizer import EmpiricalNormalization

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand, MotionLoader


# ---------------------------------------------------------------------------
# Buffers
# ---------------------------------------------------------------------------
class AMPExpertBuffer:
    """从 ``MotionCommand`` 预加载专家 AMP 观测的离线池（已配对成双帧）。

    每条 motion 算出单帧序列后，按 ``gap = history_length - 1`` 做错位配对：
    ``paired[t] = cat(single[t], single[t + gap])``。按 motion 采样权重 / 可用对数
    均匀分摊到每对，得到与原 MotionCommand 一致的采样分布（folder 权重 × 文件时长）。
    """

    def __init__(
        self,
        motion_command: "MotionCommand",
        single_dim: int,
        history_length: int,
        max_samples: int | None,
        device: str | torch.device,
        amp_root_body_name: str = "base_link",
    ) -> None:
        self.device = torch.device(device)
        self.single_dim = int(single_dim)
        assert history_length >= 2, "history_length 必须 >= 2（至少需要两帧拼接）"
        self.history_length = int(history_length)
        self.gap = self.history_length - 1
        self.amp_dim = 2 * self.single_dim

        # motion 专家单帧 root：``cfg.body_names[0]`` 在 loader 过滤后的下标（mirax2.1 为 base_link）
        root_idx = motion_command.cfg.body_names.index(amp_root_body_name)

        all_pairs: list[torch.Tensor] = []
        per_pair_w: list[torch.Tensor] = []
        skipped: list[tuple[int, int]] = []
        for i, (loader, w) in enumerate(
            zip(
                motion_command.motion_loaders,
                motion_command.motion_sample_weights.tolist(),
            )
        ):
            single = self._compute_expert_obs_single(loader, root_idx).to(self.device)
            T = single.shape[0]
            if T <= self.gap:
                skipped.append((i, T))
                continue
            older = single[: T - self.gap]                  # [T-gap, single_dim]
            newer = single[self.gap : T]                    # [T-gap, single_dim]
            paired = torch.cat([older, newer], dim=-1)      # [T-gap, 2*single_dim]
            all_pairs.append(paired)
            # 每对的权重：folder×文件总权重均摊到该 motion 的 T-gap 对
            num_pairs = paired.shape[0]
            per_pair_w.append(
                torch.full((num_pairs,), float(w) / max(num_pairs, 1), device=self.device)
            )

        if skipped:
            for i, T in skipped:
                print(
                    f"[AMPExpertBuffer] motion[{i}] 太短被跳过：T={T} <= gap={self.gap}"
                )
        assert all_pairs, (
            "所有 motion 文件长度都不足以配对双帧；请减小 history_length 或检查数据"
        )

        self.pool = torch.cat(all_pairs, dim=0)  # [N_pairs, 2*single_dim]
        weights = torch.cat(per_pair_w, dim=0)
        self.frame_weights = weights / weights.sum().clamp_min(1e-12)

        # 可选：按权重子采样 max_samples 对，减小 GPU 占用
        if max_samples is not None and self.pool.shape[0] > max_samples:
            idx = torch.multinomial(self.frame_weights, max_samples, replacement=True)
            self.pool = self.pool[idx].contiguous()
            self.frame_weights = torch.full(
                (max_samples,), 1.0 / max_samples, device=self.device
            )

        print(
            f"[AMPExpertBuffer] preloaded {self.pool.shape[0]} expert pairs "
            f"(amp_dim={self.amp_dim}, history_length={self.history_length}, gap={self.gap}) "
            f"on {self.device}"
        )

    @torch.no_grad()
    def _compute_expert_obs_single(
        self, loader: "MotionLoader", root_idx: int
    ) -> torch.Tensor:
        """一条 motion 的单帧 AMP 观测序列，形状 [T, single_dim]。"""
        # _body_*_w 形状：[T, num_bodies, *]
        root_pos = loader._body_pos_w[:, root_idx]            # [T, 3]
        root_quat = loader._body_quat_w[:, root_idx]          # [T, 4]
        root_lin_vel_w = loader._body_lin_vel_w[:, root_idx]  # [T, 3]
        root_ang_vel_w = loader._body_ang_vel_w[:, root_idx]  # [T, 3]
        joint_pos = loader.joint_pos                          # [T, N]
        joint_vel = loader.joint_vel                          # [T, N]

        root_lin_vel_b = quat_apply_inverse(root_quat, root_lin_vel_w)
        root_ang_vel_b = quat_apply_inverse(root_quat, root_ang_vel_w)
        gravity_w = torch.zeros_like(root_pos)
        gravity_w[..., 2] = -1.0
        gravity_b = quat_apply_inverse(root_quat, gravity_w)
        root_h = root_pos[:, 2:3]

        return torch.cat(
            [root_lin_vel_b, root_ang_vel_b, root_h, gravity_b, joint_pos, joint_vel],
            dim=-1,
        )

    def sample(self, batch_size: int) -> torch.Tensor:
        idx = torch.multinomial(self.frame_weights, batch_size, replacement=True)
        return self.pool[idx]


class AMPReplayBuffer:
    """FIFO replay buffer，存训练时机器人产生的（双帧已拼好的）AMP 观测。"""

    def __init__(self, capacity: int, amp_dim: int, device: str | torch.device) -> None:
        self.capacity = int(capacity)
        self.amp_dim = int(amp_dim)
        self.device = torch.device(device)
        self.buffer = torch.zeros(self.capacity, self.amp_dim, device=self.device)
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def add(self, x: torch.Tensor) -> None:
        n = int(x.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            # 只保留最后 capacity 帧
            self.buffer.copy_(x[-self.capacity :].detach().to(self.device))
            self.ptr = 0
            self.size = self.capacity
            return
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        self.buffer[idx] = x.detach().to(self.device)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> torch.Tensor | None:
        if self.size == 0:
            return None
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.buffer[idx]


class AMPObsRing:
    """每个 env 维护一个长度 ``history_length`` 的循环单帧 buffer。

    所有 env 共享一个 ``ptr``：每次 ``push`` 一帧后 ``ptr`` 推进一格。
    输出 ``get_pair`` 等价于 legged_lab 的 ``[buffer[:, 0], buffer[:, -1]]``，即
    （最早帧, 最新帧）。

    冷启动 / done reset 通过 ``reset_envs(env_ids, fill_value)``：把指定 env 的所有
    历史槽位填为当前单帧观测，保证后续 ``get_pair`` 不会返回 ``[0, current]`` 这种
    不真实的状态对。
    """

    def __init__(
        self,
        num_envs: int,
        history_length: int,
        single_dim: int,
        device: str | torch.device,
    ) -> None:
        assert history_length >= 2
        self.num_envs = int(num_envs)
        self.history_length = int(history_length)
        self.single_dim = int(single_dim)
        self.device = torch.device(device)
        self.buffer = torch.zeros(
            self.num_envs, self.history_length, self.single_dim, device=self.device
        )
        # 每个 env 是否已经完成首次填充（冷启动标记）
        self._filled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # 所有 env 共享的写入指针；指向「下一次写入」槽位（也是当前最早一帧的槽位）
        self.ptr = 0

    @torch.no_grad()
    def reset_envs(self, env_ids: torch.Tensor, fill_value: torch.Tensor) -> None:
        """指定 env 的所有历史槽位填为 ``fill_value[env_ids]``，并标记为 filled。"""
        if env_ids.numel() == 0:
            return
        self.buffer[env_ids] = (
            fill_value[env_ids].unsqueeze(1).expand(-1, self.history_length, -1)
        )
        self._filled[env_ids] = True

    @torch.no_grad()
    def reset_all(self, fill_value: torch.Tensor) -> None:
        """所有 env 都做冷启动 fill（仅在第一帧用一次）。"""
        self.buffer[:] = fill_value.unsqueeze(1).expand(-1, self.history_length, -1)
        self._filled[:] = True

    @torch.no_grad()
    def push(self, x: torch.Tensor) -> None:
        """所有 env 同时推入新一帧（覆盖原最早一帧）。"""
        self.buffer[:, self.ptr, :] = x
        self.ptr = (self.ptr + 1) % self.history_length

    @torch.no_grad()
    def get_pair(self) -> torch.Tensor:
        """返回 ``[older_frame, newest_frame]``，等价于 legged_lab 的双帧拼接顺序。"""
        # push 之后：ptr 指向再下一次的写入槽位，亦即当前最早一帧；
        # (ptr - 1) % L 是刚 push 进去的最新一帧。
        oldest_idx = self.ptr % self.history_length
        newest_idx = (self.ptr - 1) % self.history_length
        return torch.cat(
            [self.buffer[:, oldest_idx, :], self.buffer[:, newest_idx, :]],
            dim=-1,
        )


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class AMPManager:
    """协调判别器、normalizer、expert/replay/ring buffer 的薄壳。"""

    def __init__(
        self,
        env: "ManagerBasedRLEnv",
        device: str | torch.device,
        *,
        command_name: str = "motion",
        amp_reward_coef: float = 1.0,
        hidden_layer_sizes: list[int] | tuple[int, ...] = (512, 256),
        eta: float = 0.3,
        use_tanh: bool = True,
        num_heads: int = 4,
        gate_hidden: int = 128,
        gate_temp: float = 1.0,
        gate_entropy_coef: float = 1e-3,
        history_length: int = 2,
        amp_root_body_name: str | None = None,
        expert_buffer_size: int | None = 200_000,
        replay_buffer_size: int = 200_000,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 10.0,
        grad_penalty_lambda: float = 5.0,
        num_mini_batches: int = 4,
        batch_size: int = 1024,
        use_normalizer: bool = False,
        log_interval: int = 50,
    ) -> None:
        self.device = torch.device(device)
        self.command_name = command_name
        self.env_unwrapped = env
        self.motion_command = env.command_manager.get_term(command_name)
        self.robot = env.scene[self.motion_command.cfg.asset_name]
        # 缓存控制周期，AMP 风格奖励对外乘 step_dt 与 RewardManager 项尺度对齐
        try:
            self.step_dt = float(env.step_dt)
        except AttributeError:
            self.step_dt = float(env.cfg.sim.dt * env.cfg.decimation)
        # 维度：单帧 + 双帧拼接
        num_joints = int(self.robot.data.joint_pos.torch.shape[1])
        self.single_dim = 10 + 2 * num_joints
        assert history_length >= 2, "history_length 必须 >= 2"
        self.history_length = int(history_length)
        self.gap = self.history_length - 1
        self.amp_dim = 2 * self.single_dim
        self.num_envs = env.num_envs
        # 与专家 motion 侧同一刚体（默认 body_names[0]，mirax2.1 为 base_link；勿用 anchor/torso）
        if amp_root_body_name is None:
            amp_root_body_name = self.motion_command.cfg.body_names[0]
        self.amp_root_body_name = amp_root_body_name
        body_ids, _ = self.robot.find_bodies([self.amp_root_body_name], preserve_order=True)
        self._policy_amp_body_id = int(body_ids[0])

        # Discriminator（输入是双帧拼接维度）
        self.discriminator = WassersteinDiscriminator(
            input_dim=self.amp_dim,
            amp_reward_coef=amp_reward_coef,
            hidden_layer_sizes=list(hidden_layer_sizes),
            device=self.device,
            eta=eta,
            use_tanh=use_tanh,
            num_heads=num_heads,
            gate_hidden=gate_hidden,
            gate_temp=gate_temp,
            gate_entropy_coef=gate_entropy_coef,
        ).to(self.device)

        # Expert / Replay buffer 都按双帧维度
        self.expert_buffer = AMPExpertBuffer(
            self.motion_command,
            single_dim=self.single_dim,
            history_length=self.history_length,
            max_samples=expert_buffer_size,
            device=self.device,
            amp_root_body_name=self.amp_root_body_name,
        )
        self.replay_buffer = AMPReplayBuffer(replay_buffer_size, self.amp_dim, self.device)

        # 策略侧滚动单帧 buffer
        self.ring = AMPObsRing(
            num_envs=self.num_envs,
            history_length=self.history_length,
            single_dim=self.single_dim,
            device=self.device,
        )
        # 第一次 advance_and_get_amp_obs 时执行冷启动 fill
        self._cold_started = False

        # Normalizer（按双帧维度）
        if use_normalizer:
            self.normalizer = EmpiricalNormalization(shape=[self.amp_dim], until=1.0e8).to(
                self.device
            )
        else:
            self.normalizer = None

        # Optimizer
        self.optimizer = optim.Adam(self.discriminator.parameters(), lr=learning_rate)
        self.max_grad_norm = max_grad_norm
        self.grad_penalty_lambda = grad_penalty_lambda
        self.num_mini_batches = int(num_mini_batches)
        self.batch_size = int(batch_size)

        self._log_interval = int(log_interval)
        self._update_counter = 0

        print(
            f"[AMPManager] amp_root={self.amp_root_body_name}, single_dim={self.single_dim}, "
            f"amp_dim={self.amp_dim}, history_length={self.history_length}, gap={self.gap}, "
            f"expert={self.expert_buffer.pool.shape[0]}, "
            f"replay_cap={self.replay_buffer.capacity}, mini_batches={self.num_mini_batches}, "
            f"batch={self.batch_size}, reward_coef={amp_reward_coef}, eta={eta}"
        )

    # ------------------------------------------------------------------
    # Single-frame observation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compute_policy_amp_obs_single(self) -> torch.Tensor:
        """当前时刻策略侧单帧 AMP 观测；与专家 ``_compute_expert_obs_single`` 同一 body 坐标系。"""
        robot = self.robot
        bid = self._policy_amp_body_id
        root_quat_w = robot.data.body_quat_w.torch[:, bid]
        root_lin_vel_b = quat_apply_inverse(
            root_quat_w, robot.data.body_lin_vel_w.torch[:, bid]
        )
        root_ang_vel_b = quat_apply_inverse(
            root_quat_w, robot.data.body_ang_vel_w.torch[:, bid]
        )
        gravity_w = torch.zeros(
            robot.data.body_pos_w.torch.shape[0], 3, device=self.device, dtype=root_quat_w.dtype
        )
        gravity_w[..., 2] = -1.0
        gravity_b = quat_apply_inverse(root_quat_w, gravity_w)
        env_origin_z = self.env_unwrapped.scene.env_origins[:, 2:3]
        root_h = robot.data.body_pos_w.torch[:, bid, 2:3] - env_origin_z
        joint_pos = robot.data.joint_pos.torch
        joint_vel = robot.data.joint_vel.torch
        return torch.cat(
            [root_lin_vel_b, root_ang_vel_b, root_h, gravity_b, joint_pos, joint_vel],
            dim=-1,
        )

    # ------------------------------------------------------------------
    # Step：把当前单帧塞进 ring → 返回拼好的双帧 AMP obs（处理冷启动/done 重置）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def advance_and_get_amp_obs(
        self, dones: torch.Tensor | None = None
    ) -> torch.Tensor:
        cur_single = self.compute_policy_amp_obs_single()

        # 冷启动：所有 env 第一次时把 ring 全填当前帧
        if not self._cold_started:
            self.ring.reset_all(cur_single)
            self._cold_started = True

        # done reset：把刚 done 的 env 的整个 ring 槽位填当前帧（reset 后的状态），
        # 避免 (done 之前的轨迹, reset 之后的状态) 这种异常对污染判别器
        if dones is not None:
            done_mask = dones.bool().to(self.device)
            if done_mask.any():
                done_ids = done_mask.nonzero(as_tuple=False).flatten()
                self.ring.reset_envs(done_ids, cur_single)

        # 推进一帧
        self.ring.push(cur_single)
        return self.ring.get_pair()

    # ------------------------------------------------------------------
    # Reward / replay write
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_reward(self, amp_obs: torch.Tensor) -> torch.Tensor:
        normalizer = self.normalizer
        if normalizer is not None:
            # 推理阶段不更新 mean/std，避免和判别器 update() 中的 update 重复污染
            was_training = normalizer.training
            normalizer.eval()
            try:
                reward = self.discriminator.predict_amp_reward(amp_obs, normalizer=normalizer)
            finally:
                if was_training:
                    normalizer.train()
            return reward
        return self.discriminator.predict_amp_reward(amp_obs, normalizer=None)

    def record_policy(self, amp_obs: torch.Tensor) -> None:
        self.replay_buffer.add(amp_obs)

    # ------------------------------------------------------------------
    # Discriminator update
    # ------------------------------------------------------------------
    def update(self) -> dict:
        """采样 expert + policy mini-batch，迭代 ``num_mini_batches`` 次更新判别器。"""
        if self.replay_buffer.size < self.batch_size:
            # warm-up：策略缓冲不够 batch_size，先不更新
            return {
                "amp/disc_loss": 0.0,
                "amp/policy_d": 0.0,
                "amp/expert_d": 0.0,
                "amp/grad_penalty": 0.0,
            }

        sum_loss = 0.0
        sum_policy_d = 0.0
        sum_expert_d = 0.0
        sum_gp = 0.0
        last_policy_gate = None
        last_expert_gate = None

        for _ in range(self.num_mini_batches):
            policy_state = self.replay_buffer.sample(self.batch_size)
            expert_state = self.expert_buffer.sample(self.batch_size)
            assert policy_state is not None

            if self.normalizer is not None:
                # 用 expert + policy 一起更新 running mean/std，然后用同一份 mean/std
                # 显式归一化两个 batch；避免连续两次 forward 触发的 update 顺序污染
                with torch.no_grad():
                    combined = torch.cat([expert_state, policy_state], dim=0)
                    self.normalizer.update(combined)
                    mean = self.normalizer._mean
                    inv_std = 1.0 / (self.normalizer._std + self.normalizer.eps)
                policy_state = (policy_state - mean) * inv_std
                expert_state = (expert_state - mean) * inv_std

            info = self.discriminator.compute_discriminator_loss(
                policy_state, expert_state, self.grad_penalty_lambda
            )
            loss = info["disc_loss"] * 2.0  # 与 legged_lab 一致放大 2 倍

            self.optimizer.zero_grad(set_to_none=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.discriminator.parameters(), self.max_grad_norm
            )
            self.optimizer.step()

            sum_loss += float(loss.detach().item())
            sum_policy_d += float(info["policy_d"].item())
            sum_expert_d += float(info["expert_d"].item())
            sum_gp += float(info["disc_grad_penalty"].item())
            last_policy_gate = info["policy_gate_mean"]
            last_expert_gate = info["expert_gate_mean"]

        n = max(self.num_mini_batches, 1)
        self._update_counter += 1

        # gate 仅终端 print，不进 loss_dict（避免 TB / 训练日志刷屏）
        if (
            last_policy_gate is not None
            and self._log_interval > 0
            and self._update_counter % self._log_interval == 0
        ):
            policy_gate = last_policy_gate.detach().cpu().numpy()
            expert_gate = last_expert_gate.detach().cpu().numpy()
            print(
                f"[AMP] policy_gate_mean={policy_gate}, expert_gate_mean={expert_gate}",
                flush=True,
            )

        return {
            "amp/disc_loss": sum_loss / n,
            "amp/policy_d": sum_policy_d / n,
            "amp/expert_d": sum_expert_d / n,
            "amp/grad_penalty": sum_gp / n,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        out = {
            "discriminator": self.discriminator.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_counter": self._update_counter,
        }
        if self.normalizer is not None:
            out["normalizer"] = self.normalizer.state_dict()
        return out

    def load_state_dict(self, state: dict) -> None:
        self.discriminator.load_state_dict(state["discriminator"])
        try:
            self.optimizer.load_state_dict(state["optimizer"])
        except (KeyError, ValueError) as e:
            print(f"[AMPManager] load optimizer failed: {e}")
        if self.normalizer is not None and "normalizer" in state:
            try:
                self.normalizer.load_state_dict(state["normalizer"])
            except (KeyError, ValueError) as e:
                print(f"[AMPManager] load normalizer failed: {e}")
        self._update_counter = int(state.get("update_counter", 0))
