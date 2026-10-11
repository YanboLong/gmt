"""Per-environment history with explicit invalidation when a reference teleports."""

import torch


def reset_proprioception_history(env, env_ids=None):
    selection = slice(None) if env_ids is None else env_ids
    for state in getattr(env, "_tracking_proprioception_history", {}).values():
        state["valid"][selection] = False


def push_proprioception_history(env, history_key, frame, history_length):
    if not hasattr(env, "_tracking_proprioception_history"):
        env._tracking_proprioception_history = {}
    buffers = env._tracking_proprioception_history
    filled = frame.unsqueeze(1).expand(-1, history_length, -1)
    state = buffers.get(history_key)
    if state is None or state["history"].shape != filled.shape:
        history = filled.clone()
    else:
        shifted = torch.cat([state["history"][:, 1:], frame.unsqueeze(1)], dim=1)
        reset = (env.episode_length_buf == 0) | ~state["valid"]
        history = torch.where(reset[:, None, None], filled, shifted)
    buffers[history_key] = {
        "history": history,
        "valid": torch.ones(env.num_envs, dtype=torch.bool, device=frame.device),
    }
    return history
