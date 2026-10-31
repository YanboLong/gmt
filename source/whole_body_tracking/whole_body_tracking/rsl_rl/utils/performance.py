"""Optional execution optimizations; no changes to PPO objectives or safety decisions."""

from collections import defaultdict

import torch


def all_finite(tensors) -> bool:
    """One host read per device, keeping elementwise NaN/Inf checks intact."""
    by_device = defaultdict(list)
    for tensor in tensors:
        if tensor is not None:
            by_device[tensor.device].append(torch.isfinite(tensor).all())
    return all(bool(torch.stack(flags).all()) for flags in by_device.values())


def needs_clean_command(algorithm: dict) -> bool:
    return (
        not algorithm.get("prune_unused_buffers", False)
        or algorithm.get("motion_reconstruction_coef", 0.0) > 0.0
        or algorithm.get("cycle_consistency_coef", 0.0) > 0.0
    )


def prune_clean_command_observation(env_cfg, algorithm: dict) -> bool:
    """Remove only the known duplicate, noiseless command, when neither loss uses it."""
    if needs_clean_command(algorithm):
        return False
    observations = getattr(env_cfg, "observations", None)
    group = getattr(observations, "clean_command", None)
    clean = getattr(group, "command_obs", None)
    policy = getattr(getattr(observations, "policy", None), "command_obs", None)
    if clean is None or policy is None or clean.func is not policy.func:
        return False
    # This implementation has been checked to be read-only and to consume no
    # random numbers with apply_noise=False. Custom functions need their own audit.
    if (getattr(clean.func, "__module__", "") != "whole_body_tracking.tasks.tracking.mdp.observations"
            or getattr(clean.func, "__name__", "") != "motion_command_observations"):
        return False
    # Do not remove a custom group that also contains other observation terms,
    # or a corruption transform that could consume random numbers.
    if getattr(group, "enable_corruption", True):
        return False
    if any(name != "command_obs" and getattr(term, "func", None) is not None
           for name, term in vars(group).items()):
        return False
    clean_params = dict(clean.params)
    policy_params = dict(policy.params)
    if clean_params.pop("apply_noise", True) is not False:
        return False
    policy_params.pop("apply_noise", True)
    if clean_params != policy_params or clean.clip != policy.clip:
        return False
    observations.clean_command = None
    return True
