"""PPO + AMP（Adversarial Motion Priors）风格奖励。

继承自 ``PPO``，按 ``amp_cfg`` 创建 ``AMPManager``，仅在以下几个 hook 中加入 AMP 逻辑：

- ``bind_env(env)``：runner 在创建算法后调用，传入未包装环境用于构造 ``AMPManager``。
- ``amp_step(env, dones)``：rollout 每步算策略 AMP 观测 → 写入 replay buffer →
  返回风格奖励（runner 直接加到 reward 上）。
- ``update_amp()``：在 ``update()`` 之后训练判别器。
- ``extra_state_dict / load_extra_state_dict``：save/load 时持久化判别器/优化器/normalizer。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from whole_body_tracking.rsl_rl.algorithms.amp import AMPManager
from whole_body_tracking.rsl_rl.algorithms.ppo import PPO

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class AMPPPO(PPO):
    """PPO + AMP 风格奖励的算法子类。"""

    def __init__(self, *args, amp_cfg: dict | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if amp_cfg is None:
            amp_cfg = {}
        self.amp_cfg: dict = dict(amp_cfg)
        self.amp: AMPManager | None = None  # 由 ``bind_env`` 延迟创建

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def bind_env(self, env: "ManagerBasedRLEnv") -> None:
        if self.amp is not None:
            return
        env_unwrapped = getattr(env, "unwrapped", env)
        self.amp = AMPManager(env_unwrapped, device=self.device, **self.amp_cfg)

    # ------------------------------------------------------------------
    # Rollout-side hooks
    # ------------------------------------------------------------------
    def amp_step(self, env, dones: torch.Tensor | None = None) -> torch.Tensor | None:
        if self.amp is None:
            return None
        # 把当前单帧塞进 ring 并按 history_length 取出 [older, newest] 双帧 AMP obs；
        # ``dones`` 用于把刚 reset 的 env 的 ring buffer 重新填充，避免轨迹断裂污染判别器
        amp_obs = self.amp.advance_and_get_amp_obs(dones)
        reward = self.amp.predict_reward(amp_obs) * self.amp.step_dt

        # env.step 先算 task reward 再 reset；此处 robot 已是 reset 后状态。
        # 终止步勿把「新 episode 首帧」的 AMP 奖励/样本记到上一 transition。
        if dones is not None:
            live = (~dones.bool()).to(device=reward.device)
            reward = reward * live.float()
            if live.any():
                self.amp.record_policy(amp_obs[live])
        else:
            self.amp.record_policy(amp_obs)
        return reward

    # ------------------------------------------------------------------
    # Update-side hooks
    # ------------------------------------------------------------------
    def update_amp(self) -> dict:
        if self.amp is None:
            return {}
        return self.amp.update()

    # ------------------------------------------------------------------
    # Persistence hooks
    # ------------------------------------------------------------------
    def extra_state_dict(self) -> dict:
        if self.amp is None:
            return {}
        return {"amp_state_dict": self.amp.state_dict()}

    def load_extra_state_dict(self, state: dict) -> None:
        if self.amp is None or "amp_state_dict" not in state:
            return
        try:
            self.amp.load_state_dict(state["amp_state_dict"])
        except (KeyError, ValueError, RuntimeError) as e:
            print(f"[AMPPPO] load amp_state_dict failed: {e}")
