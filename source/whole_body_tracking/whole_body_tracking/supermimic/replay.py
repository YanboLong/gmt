"""Time-major replay with masked terminal windows and reset-safe history recovery."""

import torch


class ReplayBuffer:
    def __init__(self, capacity, num_envs, device="cpu", *, extra_fields=()):
        self.capacity, self.num_envs = capacity, num_envs
        self.device = torch.device(device)
        self.data = {}
        self.total = 0
        self.episode = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.extra_fields = set(extra_fields)

    def __len__(self):
        return min(self.total, self.capacity)

    def storage_fields(self, transition):
        """Fields requiring independent storage; protocol variants may share exact aliases."""
        return transition

    @torch.no_grad()
    def append(self, **transition):
        required = {
            "state",
            "next_state",
            "action",
            "context",
            "reward",
            "terminated",
            "truncated",
            "motion",
            "frame",
        } | self.extra_fields
        if transition.keys() != required:
            raise ValueError(f"Replay fields must be {sorted(required)}")
        for name, value in transition.items():
            if value.shape[0] != self.num_envs:
                raise ValueError(f"Invalid environment dimension: {name}")
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite replay field: {name}")
        transition = self.storage_fields(dict(transition, episode=self.episode))
        # Preserve the terminal state before auto-reset, including executed-action
        # history. Do not rebuild it from post-reset simulator views.
        if not self.data:
            self.data = {
                key: torch.empty((self.capacity, *value.shape), dtype=value.dtype, device=self.device)
                for key, value in transition.items()
            }
        index = self.total % self.capacity
        for key, value in transition.items():
            self.data[key][index].copy_(value.detach().to(self.device))
        done = transition["terminated"] | transition["truncated"]
        self.episode += done.to(self.device).long()
        self.total += 1

    def _starts(self, count, window):
        if len(self) < window:
            raise ValueError(f"Need {window} replay steps, have {len(self)}")
        time = torch.randint(max(0, self.total - self.capacity), self.total - window + 1, (count,), device=self.device)
        env = torch.randint(self.num_envs, (count,), device=self.device)
        return time, env

    def windows(self, count, window, device):
        start, env = self._starts(count, window)
        index = (start[:, None] + torch.arange(window, device=self.device)) % self.capacity
        batch = {key: value[index, env[:, None]].to(device) for key, value in self.data.items()}
        boundary = batch["terminated"] | batch["truncated"]
        valid = torch.cat((torch.ones_like(boundary[:, :1]), ~boundary[:, :-1]), dim=1)
        batch["valid"] = valid.long().cumprod(1).bool()
        if "physics_valid" in batch:
            batch["valid"] &= batch["physics_valid"].long().cumprod(1).bool()
        return batch

    def seeds(self, count, history_length, device):
        time, env = self._starts(count, 1)
        index = time % self.capacity
        batch = {key: value[index, env].to(device) for key, value in self.data.items()}
        times = time[:, None] + torch.arange(1 - history_length, 1, device=self.device)
        oldest = max(0, self.total - self.capacity)
        times = times.clamp_min(oldest)
        indexes = times % self.capacity
        same = self.data["episode"][indexes, env[:, None]] == self.data["episode"][index, env][:, None]
        # Pad pre-reset/overwritten history by repeating the earliest available observation.
        first = same.long().argmax(-1)
        positions = torch.arange(history_length, device=self.device)[None, :].expand(count, -1)
        positions = torch.maximum(positions, first[:, None])
        indexes = indexes.gather(1, positions)
        for key in ("state", "context", "motion", "frame"):
            batch[f"history_{key}"] = self.data[key][indexes, env[:, None]].to(device)
        return batch

    def latest_windows(self, count, window, device, env_offset=0):
        """Newest policy rollout windows, without sampling RNG or crossing resets.

        This is an online diagnostic batch, not an independent held-out dataset.
        Rotating environment IDs avoids always measuring the same subset.
        """
        if len(self) < window:
            raise ValueError(f"Need {window} replay steps, have {len(self)}")
        env = (torch.arange(min(count, self.num_envs), device=self.device) + env_offset) % self.num_envs
        index = torch.arange(self.total - window, self.total, device=self.device) % self.capacity
        batch = {key: value[index[None, :], env[:, None]].to(device) for key, value in self.data.items()}
        boundary = batch["terminated"] | batch["truncated"]
        valid = torch.cat((torch.ones_like(boundary[:, :1]), ~boundary[:, :-1]), dim=1)
        batch["valid"] = valid.long().cumprod(1).bool()
        if "physics_valid" in batch:
            batch["valid"] &= batch["physics_valid"].long().cumprod(1).bool()
        return batch
