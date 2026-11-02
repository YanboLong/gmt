"""Appendix D.1 return-based resets, across a flattened library of one-second bins."""

import math

import torch


class ReturnSampler:
    def __init__(self, lengths, fps, gamma=0.99, ema=0.2, *, min_remaining_steps=1, numerical_safety=False):
        if min_remaining_steps < 1 or int(min_remaining_steps) != min_remaining_steps:
            raise ValueError("min_remaining_steps must be a positive integer")
        self.lengths, self.fps = lengths, fps
        self.gamma, self.ema = gamma, ema
        self.min_remaining_steps = int(min_remaining_steps)
        self.numerical_safety = numerical_safety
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
        # Opt-in parity with supermimic 6a9ba33: GMT already stores G / G_max,
        # so the reference's [-80 * G_max / 25, G_max] bound is [-3.2, 1].
        # Device counters avoid synchronizing collection just to report repairs.
        self._safety_counts = {
            name: self.returns.new_zeros(())
            for name in ("nonfinite_returns", "return_clamps", "history_repairs")
        }
        self._logit_clamped_bins = self.returns.new_zeros(())

    def _eligible_ends(self, min_remaining_steps):
        lengths = self.lengths[self.motion_ids]
        # A clip shorter than the requested duration starts at frame zero;
        # retaining it does not require inventing or repeating reference frames.
        required = torch.minimum(lengths - 1, lengths.new_full(lengths.shape, min_remaining_steps))
        return torch.minimum(self.original_bin_end, lengths - required)

    def _hard_probabilities(self):
        if self.numerical_safety:
            self._repair_returns()
        logits = -25 * self.returns
        if self.numerical_safety:
            self._logit_clamped_bins.copy_(((logits.abs() > 80) & self.eligible).sum())
            logits = logits.clamp(-80, 80)
        return torch.softmax(logits.masked_fill(~self.eligible, -torch.inf), dim=0)

    def _repair_returns(self):
        self._safety_counts["nonfinite_returns"].add_((~torch.isfinite(self.returns)).sum())
        self.returns.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

    def _past_probabilities(self):
        if self.numerical_safety:
            self._repair_past_weights()
        past = self.past_weight.masked_fill(~self.eligible, 0)
        total = past.sum()
        minimum = 1e-8 if self.numerical_safety else torch.finfo(past.dtype).tiny
        return torch.where(total > 0, past / total.clamp_min(minimum), self.uniform)

    def _repair_past_weights(self):
        # Negative history weights cannot arise from a valid EMA, but a damaged
        # checkpoint must not turn the mixture into negative multinomial input.
        invalid = ~torch.isfinite(self.past_weight) | (self.past_weight < 0)
        self._safety_counts["history_repairs"].add_(invalid.sum())
        self.past_weight.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0).clamp_min_(0)

    def bins(self, motion, frame):
        local = (frame.float() / self.fps).long()
        return self.offsets[motion] + torch.minimum(local, self.counts[motion] - 1)

    def probabilities(self):
        return 0.5 * self.uniform + 0.4 * self._hard_probabilities() + 0.1 * self._past_probabilities()

    @torch.no_grad()
    def update(self, bins, returns):
        """Returns are discounted simulator returns normalized by attainable return."""
        if self.numerical_safety:
            finite = torch.isfinite(returns)
            self._safety_counts["nonfinite_returns"].add_((~finite).sum())
            self._safety_counts["return_clamps"].add_((finite & ((returns < -3.2) | (returns > 1))).sum())
            returns = torch.nan_to_num(returns, nan=0.0, posinf=1.0, neginf=-3.2).clamp(-3.2, 1.0)
            self._repair_returns()
        sums, counts = torch.zeros_like(self.returns), torch.zeros_like(self.returns)
        sums.scatter_add_(0, bins.flatten(), returns.flatten())
        counts.scatter_add_(0, bins.flatten(), torch.ones_like(returns).flatten())
        mean = sums / counts.clamp_min(1)
        updated = self.returns.lerp(mean, self.ema)
        self.returns.copy_(torch.where(counts > 0, updated, self.returns))
        self.visits += counts

    def sample(self, count):
        if self.numerical_safety:
            # Repair BEFORE lerp: otherwise even the first valid EMA increment
            # is discarded together with the old NaN history value.
            self._repair_past_weights()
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
        if self.numerical_safety:
            values.update({f"sampling_safety_{name}": value for name, value in self._safety_counts.items()})
            values["sampling_safety_logit_clamped_bins"] = self._logit_clamped_bins
        return {
            name: value for name, value in zip(values, torch.stack(list(values.values())).cpu().tolist(), strict=True)
        }

    def state_dict(self):
        state = {
            **{name: getattr(self, name).clone() for name in ("returns", "visits", "past_weight")},
            "min_remaining_steps": self.min_remaining_steps,
        }
        if self.numerical_safety:
            state["safety_counts"] = {name: value.clone() for name, value in self._safety_counts.items()}
        return state

    def load_state_dict(self, state):
        for name in ("returns", "visits", "past_weight"):
            getattr(self, name).copy_(state[name])
        if self.numerical_safety:
            for name, counter in self._safety_counts.items():
                counter.copy_(state.get("safety_counts", {}).get(name, 0))
            self._repair_returns()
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


class HierarchicalSampler:
    """GMT-Sonic's motion -> time-bin curriculum, with SuperMimic reset bounds.

    Motion probabilities use a duration prior and bounded physical difficulty.
    Conditional bin probabilities use tracking reliability and terminal failures.
    Unlike Sonic's equal partition of each clip, these are fixed-duration bins;
    the final bin may be shorter. All statistics are packed, with no library-size
    padding per environment. Returns remain diagnostics and never affect draws.
    """

    scheme = "gmt_hierarchical_v1"
    _bin_fields = ("returns", "visits", "bin_tracking_error", "bin_tracking_steps",
                   "bin_total_counts", "bin_failed_counts")
    _motion_fields = ("motion_tracking_error", "motion_tracking_steps", "motion_survival_ratio")

    def __init__(self, lengths, fps, *, cfg, motion_weights=None, min_remaining_steps=1, numerical_safety=True):
        from copy import deepcopy

        self.cfg = deepcopy(cfg).validate()
        if lengths.ndim != 1 or not len(lengths) or lengths.is_floating_point() or bool((lengths < 2).any()):
            raise ValueError("Sampler lengths must be a nonempty integer vector with at least two frames per motion")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Sampler fps must be positive and finite")
        if min_remaining_steps < 1 or int(min_remaining_steps) != min_remaining_steps:
            raise ValueError("min_remaining_steps must be a positive integer")
        self.lengths, self.fps = lengths, float(fps)
        self.gamma, self.ema = 0.99, 0.2  # Return diagnostics retain their historical meaning.
        self.min_remaining_steps = int(min_remaining_steps)
        self.numerical_safety = numerical_safety
        self.bin_frames = max(1, round(self.cfg.bin_duration_s * self.fps))
        self.bin_steps = self.bin_frames
        self.counts = torch.div(lengths - 2, self.bin_frames, rounding_mode="floor") + 1
        self.offsets = torch.cat((lengths.new_zeros(1), self.counts.cumsum(0)))
        self.motion_ids = torch.repeat_interleave(torch.arange(len(lengths), device=lengths.device), self.counts)
        n = len(self.motion_ids)
        local = torch.arange(n, device=lengths.device) - self.offsets[self.motion_ids]
        self.bin_start = local * self.bin_frames
        self.original_bin_end = torch.minimum(self.bin_start + self.bin_frames, lengths[self.motion_ids] - 1)
        required = torch.minimum(lengths - 1, lengths.new_full(lengths.shape, self.min_remaining_steps))
        self.bin_end = torch.minimum(self.original_bin_end, (lengths - required)[self.motion_ids])
        self.eligible = self.bin_end > self.bin_start
        self.eligible_count = int(self.eligible.sum())
        self.eligible_per_motion = torch.zeros(len(lengths), device=lengths.device).scatter_add_(
            0, self.motion_ids, self.eligible.float())
        self.last_eligible = self.offsets[:-1] + self.eligible_per_motion.long() - 1
        prior = lengths.float() if motion_weights is None else torch.as_tensor(
            motion_weights, device=lengths.device, dtype=torch.float32)
        if prior.shape != lengths.shape or not bool(torch.isfinite(prior).all()) or bool((prior < 0).any()):
            raise ValueError("Motion sampling prior must have one finite nonnegative weight per motion")
        if not bool(prior.sum() > 0):
            raise ValueError("Motion sampling prior must have positive total weight")
        self.motion_prior = prior / prior.sum()
        self.uniform = self.motion_prior[self.motion_ids] * self.eligible / self.eligible_per_motion[self.motion_ids]
        for name in self._bin_fields:
            setattr(self, name, torch.zeros(n, device=lengths.device))
        for name in self._motion_fields:
            setattr(self, name, torch.zeros(len(lengths), device=lengths.device))
        self._safety_counts = {name: self.returns.new_zeros(()) for name in
                               ("nonfinite_returns", "return_clamps", "nonfinite_statistics")}
        kernel = torch.tensor([self.cfg.kernel_decay**k for k in range(self.cfg.kernel_size)], device=lengths.device)
        self.kernel = kernel / kernel.sum()
        self._bin_indices = torch.arange(n, device=lengths.device)
        self.sim_steps = 0

    @property
    def in_warmup(self):
        return self.sim_steps <= round(self.cfg.warmup_s * self.fps)

    @property
    def progress(self):
        elapsed = self.sim_steps / self.fps - self.cfg.warmup_s
        if elapsed <= 0:
            return 0.0
        return min(1.0, elapsed / self.cfg.ramp_s) if self.cfg.ramp_s > 0 else 1.0

    def advance(self, steps=1):
        if steps < 0 or int(steps) != steps:
            raise ValueError("Sampler clock increment must be a nonnegative integer")
        self.sim_steps += int(steps)

    def bins(self, motion, frame):
        local = torch.div(frame.clamp_min(0), self.bin_frames, rounding_mode="floor")
        return self.offsets[motion] + torch.minimum(local, self.counts[motion] - 1)

    def _sum_by_motion(self, value):
        return self.motion_prior.new_zeros(len(self.lengths)).scatter_add_(0, self.motion_ids, value)

    def _multiplier(self, error, failure, reliable, reference):
        difficulty = error + self.cfg.difficulty_fail_weight * failure
        mult = (difficulty / reference.clamp_min(1e-6)).clamp_min(1e-6).pow(self.cfg.difficulty_power)
        mult = mult.clamp(self.cfg.difficulty_min_mult, self.cfg.difficulty_max_mult)
        return 1 + reliable * (mult - 1)

    def motion_probabilities(self):
        error = torch.nan_to_num(self.motion_tracking_error, nan=0.0, posinf=self.cfg.tracking_error_clip,
                                 neginf=0.0).clamp(0, self.cfg.tracking_error_clip)
        survival = torch.nan_to_num(self.motion_survival_ratio, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        reliable = torch.nan_to_num(self.motion_tracking_steps, nan=0.0) >= self.cfg.tracking_min_steps
        difficulty = error + self.cfg.difficulty_fail_weight * (1 - survival)
        reference = torch.nanmedian(torch.where(reliable, difficulty, torch.nan))
        reference = torch.nan_to_num(reference, nan=1.0)
        mult = self._multiplier(error, 1 - survival, reliable.float(), reference)
        adaptive = self.motion_prior * mult
        adaptive = adaptive / adaptive.sum().clamp_min(1e-12)
        uniform_weight = max(self.cfg.uniform_floor, 1 - self.progress)
        return (1 - uniform_weight) * adaptive + uniform_weight * self.motion_prior

    def _bin_terms(self):
        counts = torch.nan_to_num(self.bin_total_counts, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
        failures = torch.nan_to_num(self.bin_failed_counts, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
        failure_rate = (failures / counts.clamp_min(1e-6)).clamp(0, 1)
        failure = failure_rate * (counts / self.cfg.bin_min_count).clamp(0, 1)
        error = torch.nan_to_num(self.bin_tracking_error, nan=0.0, posinf=self.cfg.tracking_error_clip,
                                 neginf=0.0).clamp(0, self.cfg.tracking_error_clip)
        steps = torch.nan_to_num(self.bin_tracking_steps, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
        reliable = (steps / self.cfg.tracking_bin_min_steps).clamp(0, 1) * self.eligible
        difficulty = error + self.cfg.difficulty_fail_weight * failure
        reliable_sum = self._sum_by_motion(reliable)
        reference = self._sum_by_motion(difficulty * reliable) / reliable_sum.clamp_min(1e-12)
        reference = torch.where(reliable_sum > 0, reference, 1.0)
        mult = self._multiplier(error, failure, reliable, reference[self.motion_ids])
        hard = (counts >= self.cfg.hard_fail_min_count) & (failure_rate >= self.cfg.hard_fail_threshold) & self.eligible
        return mult, hard

    def conditional_probabilities(self):
        """Packed P(bin | motion), normalized independently on each valid segment."""
        mult, hard = self._bin_terms()
        uniform = self.eligible / self.eligible_per_motion[self.motion_ids]
        raw = (mult + self.cfg.bin_uniform_ratio) * uniform
        probability = torch.zeros_like(raw)
        # Forward-looking smoothing transfers difficulty to earlier starts;
        # it never crosses a clip boundary or reintroduces excluded tail bins.
        for k in range(self.cfg.kernel_size):
            following = torch.minimum(self._bin_indices + k, self.last_eligible[self.motion_ids])
            probability += self.kernel[k] * raw[following]
        probability *= self.eligible
        probability *= torch.where(hard, self.cfg.hard_fail_attenuation, 1.0)
        lower = torch.where(hard, self.cfg.bin_hard_min_mult, self.cfg.bin_min_mult) * uniform
        upper = self.cfg.bin_max_mult * uniform
        # Same bounded normalization as GMT-Sonic. The final residual is spread
        # over available slack so its last normalization cannot break a bound.
        for _ in range(20):
            probability /= self._sum_by_motion(probability)[self.motion_ids].clamp_min(1e-12)
            probability = probability.clamp(min=lower, max=upper)
        residual = 1 - self._sum_by_motion(probability)
        slack = torch.where(residual[self.motion_ids] >= 0, upper - probability, probability - lower).clamp_min(0)
        probability += residual[self.motion_ids] * slack / self._sum_by_motion(slack)[self.motion_ids].clamp_min(1e-12)
        return probability

    def probabilities(self):
        return self.motion_probabilities()[self.motion_ids] * self.conditional_probabilities()

    def sample(self, count):
        if count == 0:
            empty = self.lengths.new_empty(0)
            return empty, empty.clone()
        motion = torch.multinomial(self.motion_probabilities(), count, replacement=True)
        conditional = self.conditional_probabilities()
        # A packed CDF performs the second draw without materializing an
        # environments x library-bins matrix. Double precision prevents distant
        # clips' small bins disappearing in a long global prefix sum.
        cdf = torch.cat((conditional.new_zeros(1, dtype=torch.float64), conditional.double().cumsum(0)))
        lo, hi = cdf[self.offsets[motion]], cdf[self.offsets[motion + 1]]
        value = lo + torch.rand(count, device=motion.device, dtype=torch.float64) * (hi - lo)
        selected = torch.searchsorted(cdf[1:], value, right=True)
        selected = torch.minimum(torch.maximum(selected, self.offsets[motion]), self.last_eligible[motion])
        start, end = self.bin_start[selected], self.bin_end[selected]
        frame = start + (torch.rand(count, device=motion.device) * (end - start)).long()
        return motion, frame

    def _update_mean(self, destination, seen, sums, counts):
        mean = sums / counts.clamp_min(1e-12)
        mixed = torch.where(seen > 0, destination.lerp(mean, self.cfg.metrics_alpha), mean)
        destination.copy_(torch.where(counts > 0, mixed, destination))

    @torch.no_grad()
    def update_episodes(self, motions, start_frames, episode_lengths, failed, normalized_returns,
                        bin_ids, error_sums, error_counts, max_episode_steps):
        """Consume completed episodes using PRE-reset motion and frame identities.

        ``bin_ids`` are compact contiguous slots starting at each episode's bin;
        unused slots have zero error counts. Successful episodes supply physical
        errors. Every traversed bin gets a visit; only the last executed bin gets
        a failure, independently of whether that bin is eligible as a reset.
        """
        if not len(motions):
            return
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        positive = (episode_lengths > 0).float()
        start_bins = self.bins(motions, start_frames)
        finite = torch.isfinite(normalized_returns)
        self._safety_counts["nonfinite_returns"].add_((~finite).sum())
        self._safety_counts["return_clamps"].add_((finite & ((normalized_returns < -3.2) | (normalized_returns > 1))).sum())
        returns = torch.nan_to_num(normalized_returns, nan=0.0, posinf=1.0, neginf=-3.2).clamp(-3.2, 1.0)
        return_sum, return_n = torch.zeros_like(self.returns), torch.zeros_like(self.visits)
        return_sum.scatter_add_(0, start_bins, returns * positive)
        return_n.scatter_add_(0, start_bins, positive)
        self.returns.copy_(torch.where(return_n > 0, self.returns.lerp(return_sum / return_n.clamp_min(1), self.ema),
                                       self.returns))
        self.visits += return_n
        achievable = (self.lengths[motions] - 1 - start_frames).clamp(1, max_episode_steps)
        survival = (episode_lengths / achievable).clamp(0, 1) * positive
        motion_n = torch.zeros_like(self.motion_survival_ratio).scatter_add_(0, motions, positive)
        survival_sum = torch.zeros_like(motion_n).scatter_add_(0, motions, survival)
        self.motion_survival_ratio.copy_(torch.where(
            motion_n > 0, self.motion_survival_ratio.lerp(survival_sum / motion_n.clamp_min(1), self.cfg.metrics_alpha),
            self.motion_survival_ratio))
        if self.in_warmup:
            return
        finite_stats = torch.isfinite(error_sums) & torch.isfinite(error_counts) & (error_counts >= 0)
        self._safety_counts["nonfinite_statistics"].add_((~finite_stats).sum())
        keep = finite_stats & (~failed[:, None]) & positive[:, None].bool()
        errors = torch.where(keep, error_sums, 0.0).clamp_min(0)
        counts = torch.where(keep, error_counts, 0.0).clamp_min(0)
        errors = torch.minimum(errors, counts * self.cfg.tracking_error_clip)
        sum_by_bin = torch.zeros_like(self.bin_tracking_error).scatter_add_(0, bin_ids.flatten(), errors.flatten())
        count_by_bin = torch.zeros_like(self.bin_tracking_steps).scatter_add_(0, bin_ids.flatten(), counts.flatten())
        self._update_mean(self.bin_tracking_error, self.bin_tracking_steps, sum_by_bin, count_by_bin)
        self.bin_tracking_steps += count_by_bin
        episode_steps = counts.sum(-1)
        episode_mean = errors.sum(-1) / episode_steps.clamp_min(1)
        valid = (episode_steps > 0).float()
        sum_by_motion = torch.zeros_like(motion_n).scatter_add_(0, motions, episode_mean * valid)
        count_by_motion = torch.zeros_like(motion_n).scatter_add_(0, motions, valid)
        self._update_mean(self.motion_tracking_error, self.motion_tracking_steps, sum_by_motion, count_by_motion)
        self.motion_tracking_steps.scatter_add_(0, motions, episode_steps)
        end_bins = self.bins(motions, start_frames + (episode_lengths - 1).clamp_min(0))
        # Slots beyond a short clip may be clamped to its last bin by the caller;
        # use the unique expected sequence to avoid counting that bin repeatedly.
        expected = start_bins[:, None] + torch.arange(bin_ids.shape[1], device=bin_ids.device)
        visited = (bin_ids == expected) & (expected <= end_bins[:, None]) & positive[:, None].bool()
        visits = torch.zeros_like(self.bin_total_counts).scatter_add_(0, bin_ids.flatten(), visited.float().flatten())
        failures = torch.zeros_like(visits).scatter_add_(0, end_bins, failed.float() * positive)
        decay = torch.where(motion_n[self.motion_ids] > 0, 1 - self.cfg.count_decay, 1.0)
        self.bin_total_counts.mul_(decay).add_(visits)
        self.bin_failed_counts.mul_(decay).add_(failures)

    @torch.no_grad()
    def metrics(self):
        probability = self.probabilities()
        motion_probability = self.motion_probabilities()
        def entropy(p):
            return -(p * p.clamp_min(1e-30).log()).sum() / math.log(len(p)) if len(p) > 1 else p.new_zeros(())
        visited = (self.visits > 0) & self.eligible
        available = self.lengths[self.motion_ids] - 1
        widths = (self.bin_end - self.bin_start).clamp_min(1)
        short_starts = (self.bin_end - torch.maximum(self.bin_start, available - 2)).clamp_min(0)
        reliable = ((self.motion_tracking_steps >= self.cfg.tracking_min_steps)
                    & torch.isfinite(self.motion_tracking_steps) & torch.isfinite(self.motion_tracking_error))
        # Survival is an internal zero-initialized EMA, not the measured mean
        # survival of completed episodes. Unvisited clips have no estimate yet.
        survival_observed = (self._sum_by_motion((self.visits > 0).float()) > 0) & torch.isfinite(
            self.motion_survival_ratio)
        _, hard = self._bin_terms()
        values = dict(
            sampling_entropy=entropy(probability[self.eligible]), sampling_top1_prob=probability.max(),
            sampling_top1_bin=probability.argmax() / len(probability),
            motion_sampling_prob_entropy=entropy(motion_probability),
            sampling_visited_fraction=visited.sum() / self.eligible_count,
            sampling_eligible_bin_fraction=self.eligible.float().mean(),
            sampling_remaining_steps_mean=(probability * (available - (self.bin_start + self.bin_end - 1) / 2)).sum(),
            sampling_short_tail_prob=(probability * short_starts / widths).sum(),
            sampling_motion_max_prob=motion_probability.max(), sampling_progress=probability.new_tensor(self.progress),
            sampling_reliable_motion_fraction=reliable.float().mean(),
            sampling_hard_bin_fraction=hard.sum() / self.eligible_count,
        )
        if reliable.any():
            values.update(sampling_tracking_error_mean=self.motion_tracking_error[reliable].mean(),
                          sampling_tracking_error_max=self.motion_tracking_error[reliable].max())
        if survival_observed.any():
            values["sampling_survival_ema_visited_mean"] = self.motion_survival_ratio[survival_observed].mean()
        if visited.any():
            values.update(sampling_return_mean=self.returns[visited].mean(), sampling_return_min=self.returns[visited].min(),
                          sampling_return_max=self.returns[visited].max())
        values.update({f"sampling_safety_{name}": value for name, value in self._safety_counts.items()})
        return dict(zip(values, torch.stack(list(values.values())).cpu().tolist(), strict=True))

    def state_dict(self):
        return dict(
            scheme=self.scheme, config=self.cfg.to_dict(), lengths=self.lengths.clone(), fps=self.fps,
            min_remaining_steps=self.min_remaining_steps, motion_prior=self.motion_prior.clone(), gamma=self.gamma,
            sim_steps=self.sim_steps,
            **{name: getattr(self, name).clone() for name in (*self._bin_fields, *self._motion_fields)},
            safety_counts={name: value.clone() for name, value in self._safety_counts.items()},
        )

    def load_state_dict(self, state):
        if "scheme" not in state:
            # Old return EMAs cannot reconstruct physical tracking/survival
            # statistics, and one-second bin IDs cannot label two-second bins.
            for name in (*self._bin_fields, *self._motion_fields):
                getattr(self, name).zero_()
            for value in self._safety_counts.values():
                value.zero_()
            self.sim_steps = 0
            print("[SuperMimic] Migrated return sampler to GMT hierarchical sampling; "
                  "physical sampling statistics and sampling warmup restart. Policy/optimizer weights are retained.")
            return
        if state["scheme"] != self.scheme or state["config"] != self.cfg.to_dict():
            raise ValueError("Resume hierarchical sampler scheme/configuration mismatch")
        if state["fps"] != self.fps or state["min_remaining_steps"] != self.min_remaining_steps:
            raise ValueError("Resume hierarchical sampler frame rate or minimum remaining duration mismatch")
        if not torch.equal(state["lengths"].to(self.lengths), self.lengths) or not torch.equal(
            state["motion_prior"].to(self.motion_prior), self.motion_prior):
            raise ValueError("Resume hierarchical sampler motion library/prior mismatch")
        for value in self._safety_counts.values():
            value.zero_()
        for name in (*self._bin_fields, *self._motion_fields):
            value = getattr(self, name)
            value.copy_(state[name])
            self._safety_counts["nonfinite_statistics"].add_((~torch.isfinite(value)).sum())
            value.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            if name != "returns":
                value.clamp_min_(0)
        for name, value in state.get("safety_counts", {}).items():
            if name in self._safety_counts:
                self._safety_counts[name].add_(value)
        self.motion_survival_ratio.clamp_(0, 1)
        self.gamma, self.sim_steps = state["gamma"], int(state["sim_steps"])
