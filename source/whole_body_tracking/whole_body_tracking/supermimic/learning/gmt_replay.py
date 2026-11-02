"""Share repeated dynamics and executed actions without reducing replay precision."""

import torch

from .replay import ReplayBuffer


class GmtReplayBuffer(ReplayBuffer):
    def __init__(self, *args, extra_fields=(), layout=None, **kwargs):
        super().__init__(*args, extra_fields=(*extra_fields, "push", "push_countdown"), **kwargs)
        from ..mdp.gmt_state import GmtStateLayout

        self.layout = layout or GmtStateLayout()
        self.static_context = None

    @torch.no_grad()
    def append(self, **transition):
        # The captured pre-reset next state ends with the executed action, even
        # on a terminal step. Preserve this invariant instead of storing 29 more
        # floats per transition (453 MiB at 4096 environments x 1000 steps).
        next_state, action = transition["next_state"], transition["action"]
        start = self.layout.physical_dim
        if next_state.shape != (self.num_envs, self.layout.state_dim) or not torch.equal(next_state[..., start:], action):
            raise ValueError("GMT next_state must contain the same executed action as transition.action")
        context = transition["context"]
        if context.shape != (self.num_envs, self.layout.context_dim):
            raise ValueError("GMT replay context does not match its simulated articulation")
        offset_end = 1 + self.layout.action_dim
        static = torch.cat((context[:, :1], context[:, offset_end:]), -1).to(self.device)
        if self.static_context is None:
            self.static_context = static.clone()
        elif not torch.equal(static, self.static_context):
            raise ValueError("Startup dynamics changed while replay still contains transitions")
        super().append(**dict(transition, context=context[:, 1:offset_end]))
        self.data["action"] = self.data["next_state"][..., start:]

    def storage_fields(self, transition):
        return {key: value for key, value in transition.items() if key != "action"}

    def _context(self, offset, env, device):
        fixed = self.static_context[env].to(device)
        return torch.cat((fixed[..., :1], offset, fixed[..., 1:]), -1)

    def _batch(self, index, env, device):
        batch = {key: value[index, env].to(device) for key, value in self.data.items() if key != "action"}
        batch["action"] = batch["next_state"][..., self.layout.physical_dim:]
        batch["context"] = self._context(batch["context"], env.expand_as(index), device)
        return batch

    @staticmethod
    def _mask(batch):
        boundary = batch["terminated"] | batch["truncated"]
        valid = torch.cat((torch.ones_like(boundary[:, :1]), ~boundary[:, :-1]), 1)
        batch["valid"] = valid.long().cumprod(1).bool()
        if "physics_valid" in batch:
            # A failed solver transition is not a zero-increment training target.
            batch["valid"] &= batch["physics_valid"].long().cumprod(1).bool()
        return batch

    def windows(self, count, window, device):
        start, env = self._starts(count, window)
        index = (start[:, None] + torch.arange(window, device=self.device)) % self.capacity
        return self._mask(self._batch(index, env[:, None], device))

    def latest_windows(self, count, window, device, env_offset=0):
        if len(self) < window:
            raise ValueError(f"Need {window} replay steps, have {len(self)}")
        env = (torch.arange(min(count, self.num_envs), device=self.device) + env_offset) % self.num_envs
        index = torch.arange(self.total - window, self.total, device=self.device) % self.capacity
        return self._mask(self._batch(index[None, :].expand(len(env), -1), env[:, None], device))

    def seeds(self, count, history_length, device):
        time, env = self._starts(count, 1)
        index = time % self.capacity
        batch = self._batch(index, env, device)
        times = time[:, None] + torch.arange(1 - history_length, 1, device=self.device)
        indexes = times.clamp_min(max(0, self.total - self.capacity)) % self.capacity
        same = self.data["episode"][indexes, env[:, None]] == self.data["episode"][index, env][:, None]
        first = same.long().argmax(-1)
        positions = torch.maximum(
            torch.arange(history_length, device=self.device)[None].expand(count, -1), first[:, None]
        )
        indexes = indexes.gather(1, positions)
        for key in ("state", "context", "motion", "frame"):
            value = self.data[key][indexes, env[:, None]].to(device)
            if key == "context":
                value = self._context(value, env[:, None].expand_as(indexes), device)
            batch[f"history_{key}"] = value
        return batch
