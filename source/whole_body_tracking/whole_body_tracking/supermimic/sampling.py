"""Appendix D.1 return-based resets, across a flattened library of one-second bins."""

import math

import torch


class ReturnSampler:
    def __init__(self, lengths, fps, gamma=0.99, ema=0.2):
        self.lengths, self.fps = lengths, fps
        self.gamma, self.ema = gamma, ema
        self.counts = ((lengths - 1).float() / fps).ceil().long().clamp_min(1)
        self.offsets = torch.cat((lengths.new_zeros(1), self.counts.cumsum(0)))
        n = int(self.offsets[-1])
        self.returns = torch.zeros(n, device=lengths.device)
        self.visits = torch.zeros(n, device=lengths.device)
        self.past_weight = torch.ones(n, device=lengths.device) / n
        self.motion_ids = torch.repeat_interleave(torch.arange(len(lengths), device=lengths.device), self.counts)

    def bins(self, motion, frame):
        local = (frame.float() / self.fps).long()
        return self.offsets[motion] + torch.minimum(local, self.counts[motion] - 1)

    def probabilities(self):
        hard = torch.softmax(-25 * self.returns, dim=0)
        past = self.past_weight / self.past_weight.sum()
        return 0.5 / len(hard) + 0.4 * hard + 0.1 * past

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
        self.past_weight.lerp_(torch.softmax(-25 * self.returns, dim=0), 0.001)
        bins = torch.multinomial(self.probabilities(), count, replacement=True)
        motion = torch.searchsorted(self.offsets[1:], bins, right=True)
        # Keep at least one next frame; sample uniformly inside the selected one-second bin.
        start = ((bins - self.offsets[motion]) * self.fps).long()
        end = torch.minimum(start + int(round(self.fps)), self.lengths[motion] - 1)
        frame = start + (torch.rand(count, device=bins.device) * (end - start).clamp_min(1)).long()
        return motion, frame.clamp_min(0)

    @torch.no_grad()
    def metrics(self):
        """Global one-second-bin distribution, not the unrelated PPO error sampler."""
        probability = self.probabilities()
        motion_probability = torch.zeros_like(self.lengths, dtype=probability.dtype)
        motion_probability.scatter_add_(0, self.motion_ids, probability)

        def entropy(p):
            return -(p * p.clamp_min(1e-30).log()).sum() / math.log(len(p)) if len(p) > 1 else p.new_zeros(())

        visited = self.visits > 0
        values = dict(
            sampling_entropy=entropy(probability),
            sampling_top1_prob=probability.max(),
            sampling_top1_bin=probability.argmax() / len(probability),
            motion_sampling_prob_entropy=entropy(motion_probability),
            sampling_visited_fraction=visited.float().mean(),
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
        return {name: getattr(self, name).clone() for name in ("returns", "visits", "past_weight")}

    def load_state_dict(self, state):
        for name, value in state.items():
            getattr(self, name).copy_(value)
