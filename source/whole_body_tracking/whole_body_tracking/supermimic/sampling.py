"""Appendix D.1 return-based resets, across a flattened library of one-second bins."""

import math

import torch


class ReturnSampler:
    def __init__(self, lengths, fps, gamma=0.99, ema=0.2, *, min_remaining_steps=1):
        if min_remaining_steps < 1 or int(min_remaining_steps) != min_remaining_steps:
            raise ValueError("min_remaining_steps must be a positive integer")
        self.lengths, self.fps = lengths, fps
        self.gamma, self.ema = gamma, ema
        self.min_remaining_steps = int(min_remaining_steps)
        # Preserve original bin IDs so old checkpoints still map to the same
        # motion/frame ranges. Eligibility changes the distribution, not IDs.
        self.counts = ((lengths - 1).float() / fps).ceil().long().clamp_min(1)
        self.offsets = torch.cat((lengths.new_zeros(1), self.counts.cumsum(0)))
        n = int(self.offsets[-1])
        self.returns = torch.zeros(n, device=lengths.device)
        self.visits = torch.zeros(n, device=lengths.device)
        self.motion_ids = torch.repeat_interleave(torch.arange(len(lengths), device=lengths.device), self.counts)
        local_bin = torch.arange(n, device=lengths.device) - self.offsets[self.motion_ids]
        self.bin_start = (local_bin * fps).long()
        self.original_bin_end = torch.minimum(((local_bin + 1) * fps).long(), lengths[self.motion_ids] - 1)
        self.bin_end = self._eligible_ends(self.min_remaining_steps)
        self.eligible = self.bin_end > self.bin_start
        self.eligible_count = int(self.eligible.sum())
        if not self.eligible_count:
            raise ValueError("No motion has a valid reset frame with a next frame")
        self.uniform = self.eligible.float() / self.eligible_count
        self.past_weight = self.uniform.clone()

    def _eligible_ends(self, min_remaining_steps):
        lengths = self.lengths[self.motion_ids]
        # A clip shorter than the requested duration starts at frame zero;
        # retaining it does not require inventing or repeating reference frames.
        required = torch.minimum(lengths - 1, lengths.new_full(lengths.shape, min_remaining_steps))
        return torch.minimum(self.original_bin_end, lengths - required)

    def _hard_probabilities(self):
        return torch.softmax((-25 * self.returns).masked_fill(~self.eligible, -torch.inf), dim=0)

    def _past_probabilities(self):
        past = self.past_weight.masked_fill(~self.eligible, 0)
        total = past.sum()
        return torch.where(total > 0, past / total.clamp_min(torch.finfo(past.dtype).tiny), self.uniform)

    def bins(self, motion, frame):
        local = (frame.float() / self.fps).long()
        return self.offsets[motion] + torch.minimum(local, self.counts[motion] - 1)

    def probabilities(self):
        return 0.5 * self.uniform + 0.4 * self._hard_probabilities() + 0.1 * self._past_probabilities()

    @torch.no_grad()
    def update(self, bins, returns):
        """Returns are discounted simulator returns normalized by attainable return."""
        sums, counts = torch.zeros_like(self.returns), torch.zeros_like(self.returns)
        sums.scatter_add_(0, bins.flatten(), returns.flatten())
        counts.scatter_add_(0, bins.flatten(), torch.ones_like(returns).flatten())
        mean = sums / counts.clamp_min(1)
        updated = self.returns.lerp(mean, self.ema)
        self.returns.copy_(torch.where(counts > 0, updated, self.returns))
        self.visits += counts

    def sample(self, count):
        self.past_weight.lerp_(self._hard_probabilities(), 0.001)
        bins = torch.multinomial(self.probabilities(), count, replacement=True)
        start, end = self.bin_start[bins], self.bin_end[bins]
        # Sample the valid interval directly. Clamping a draw from the full bin
        # would pile probability mass onto its last permitted start frame.
        frame = start + (torch.rand(count, device=bins.device) * (end - start)).long()
        return self.motion_ids[bins], frame

    @torch.no_grad()
    def metrics(self):
        """Global one-second-bin distribution, not the unrelated PPO error sampler."""
        probability = self.probabilities()
        motion_probability = torch.zeros_like(self.lengths, dtype=probability.dtype)
        motion_probability.scatter_add_(0, self.motion_ids, probability)

        def entropy(p):
            return -(p * p.clamp_min(1e-30).log()).sum() / math.log(len(p)) if len(p) > 1 else p.new_zeros(())

        visited = (self.visits > 0) & self.eligible
        available = self.lengths[self.motion_ids] - 1
        widths = (self.bin_end - self.bin_start).clamp_min(1)
        short_starts = (self.bin_end - torch.maximum(self.bin_start, available - 2)).clamp_min(0)
        values = dict(
            sampling_entropy=entropy(probability[self.eligible]),
            sampling_top1_prob=probability.max(),
            sampling_top1_bin=probability.argmax() / len(probability),
            motion_sampling_prob_entropy=entropy(motion_probability),
            sampling_visited_fraction=visited.sum() / self.eligible_count,
            sampling_eligible_bin_fraction=self.eligible.float().mean(),
            sampling_remaining_steps_mean=(probability * (available - (self.bin_start + self.bin_end - 1) / 2)).sum(),
            sampling_short_tail_prob=(probability * short_starts / widths).sum(),
        )
        if visited.any():
            observed = self.returns[visited]
            values.update(
                sampling_return_mean=observed.mean(),
                sampling_return_min=observed.min(),
                sampling_return_max=observed.max(),
            )
        return {
            name: value for name, value in zip(values, torch.stack(list(values.values())).cpu().tolist(), strict=True)
        }

    def state_dict(self):
        return {
            **{name: getattr(self, name).clone() for name in ("returns", "visits", "past_weight")},
            "min_remaining_steps": self.min_remaining_steps,
        }

    def load_state_dict(self, state):
        for name in ("returns", "visits", "past_weight"):
            getattr(self, name).copy_(state[name])
        old_minimum = state.get("min_remaining_steps", 1)
        if old_minimum != self.min_remaining_steps:
            # A partial bin's previous return may have come mostly from now
            # excluded terminal frames. Relearn only changed bins, retaining
            # statistics for every unaffected interval and all policy weights.
            changed = self._eligible_ends(old_minimum) != self.bin_end
            self.returns[changed], self.visits[changed] = 0, 0
            self.past_weight[changed] = self.uniform[changed]
            print(
                f"[SuperMimic] Reset sampler minimum remaining steps: {old_minimum} -> {self.min_remaining_steps}; "
                f"cleared statistics for {int(changed.sum())} changed bins"
            )
        self.past_weight.copy_(self._past_probabilities())
