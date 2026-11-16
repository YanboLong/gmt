"""Pool-boundary state preservation and episode-weighted distributed metrics."""

from contextlib import contextmanager

import torch


@contextmanager
def preserve_observation_history(env, reset_ids):
    """A partial Isaac reset computes observations for every environment.

    Preserve the other rows, including both Isaac circular-buffer layouts.
    Simulator state and command/episode counters are reset only by env_ids.
    """
    keep = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    keep[reset_ids] = False
    saved = []
    manager = getattr(env, "observation_manager", None)
    for group in getattr(manager, "_group_obs_term_history_buffer", {}).values():
        for buffer in group.values():
            if buffer._buffer is not None:
                saved.append((buffer, buffer._buffer[:, keep].clone(),
                              buffer._num_pushes[keep].clone(), getattr(buffer, "_pointer", None)))
    # GMT's Sonic history and high-pass noise have additional per-env state.
    from whole_body_tracking.tasks.tracking.mdp import observations
    custom = {key: value[keep].clone() for key, value in observations._proprioception_buffers.items()
              if key[0] == id(env)}
    noise = observations._waist_hf_noise_state.get(id(env), {})
    noise_saved = {key: noise[key][keep].clone() for key in ("x_prev", "y_prev") if key in noise}
    try:
        yield
    finally:
        for buffer, values, pushes, old_pointer in saved:
            if old_pointer is not None:
                # Old Isaac buffers share a circular pointer across all envs.
                values = torch.roll(values, shifts=buffer._pointer - old_pointer, dims=0)
            buffer._buffer[:, keep] = values
            buffer._num_pushes[keep] = pushes
        for key, value in custom.items():
            observations._proprioception_buffers[key][keep] = value
        for key, value in noise_saved.items():
            noise[key][keep] = value


class EpisodeMetrics:
    """Accumulate only real completed episodes; each episode has equal weight.

    Step reward includes every environment, so it is not censored by episode
    length immediately after a reset. Reductions run once per valid rollout.
    """

    def __init__(self, device):
        self.device = device
        self.records = []
        self.totals = torch.zeros(5, dtype=torch.float64, device=device)

    def record(self, rewards, done_ids, episode_rewards, episode_lengths, info):
        count = done_ids.numel()
        self.totals[3] += rewards.double().sum()
        self.totals[4] += rewards.numel()
        if not count:
            return
        self.totals[0] += count
        self.totals[1] += episode_rewards[done_ids].double().sum()
        self.totals[2] += episode_lengths[done_ids].double().sum()
        if info:
            values = [torch.as_tensor(value, device=self.device).detach() for value in info.values()]
            # Batch scalar metrics: avoid a CUDA kernel and scalar transfer per
            # key on every simulator step. stack also snapshots mutable logs.
            values = torch.stack([value.reshape(()) if value.numel() == 1 else value.mean() for value in values])
            self.records.append((tuple(info), values.double(), count))

    def reduce(self):
        keys = sorted({key for names, _, _ in self.records for key in names})
        if torch.distributed.is_initialized():
            all_keys = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(all_keys, keys)
            keys = sorted({key for group in all_keys for key in group})
        positions = {key: i for i, key in enumerate(keys)}
        indices = {}
        pairs = self.totals.new_zeros((len(keys), 2))
        terminations = {}
        for names, values, count in self.records:
            if names not in indices:
                indices[names] = torch.tensor([positions[key] for key in names], device=self.device, dtype=torch.long)
            pairs.index_add_(0, indices[names], torch.stack((values * count, torch.full_like(values, count)), dim=1))
            for i, key in enumerate(names):
                if key.startswith("Episode_Termination/"):
                    # Isaac reports latest-outcome fractions over all envs.
                    terminations[positions[key]] = values[i]
        if terminations:
            rows = list(terminations)
            pairs[rows, 0] = torch.stack(list(terminations.values()))
            pairs[rows, 1] = 1
        packed = torch.cat([self.totals, pairs.flatten()])
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(packed)
        packed = packed.cpu().tolist()  # one host transfer per rollout
        count, rewards, lengths, step_reward, steps = packed[:5]
        metrics = {}
        for index, key in enumerate(keys):
            value, weight = packed[5 + 2 * index:7 + 2 * index]
            if weight:
                metrics[key] = value / weight
        metrics["Train/completed_episodes"] = count
        metrics["Train/mean_step_reward"] = step_reward / max(steps, 1)
        return metrics, ([rewards / count] if count else []), ([lengths / count] if count else [])
