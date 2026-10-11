"""Continuous termination state owned by one environment, without simulator imports."""

import math

import torch


def reset_termination_counters(env, env_ids=None):
    """Clear streaks after an episode reset or an in-episode motion resample."""
    selection = slice(None) if env_ids is None else env_ids
    for counter in getattr(env, "_tracking_termination_counters", {}).values():
        counter[selection] = 0


def check_continuous_termination(env, condition, func_name, duration_seconds=0.5):
    """Require an uninterrupted violation within the current reference segment."""
    if not hasattr(env, "_tracking_termination_counters"):
        env._tracking_termination_counters = {}
    counters = env._tracking_termination_counters
    if func_name not in counters:
        counters[func_name] = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    counter = counters[func_name]

    # ManagerBasedRLEnv increments episode_length_buf before checking termination.
    # The first post-reset check therefore sees 1, not 0.
    counter.masked_fill_(env.episode_length_buf <= 1, 0)
    condition_int = condition.long()
    counter.mul_(condition_int).add_(condition_int)
    control_dt = env.cfg.decimation * env.cfg.sim.dt
    threshold = max(1, math.ceil(duration_seconds / control_dt))
    return counter >= threshold
