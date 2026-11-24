"""S0-native catalogue sampling, independent of GMT's resident clip/bin sampler.

Only per-bin metadata and counters are resident. In particular, there is no
frame-to-bin array proportional to the number of frames in the whole library.
The caller supplies pre-reset motion identities and real failure flags once per
control step, and schedules synchronization between complete PPO iterations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.distributed as dist

from .motion_catalog import catalogue_digest


@dataclass(frozen=True)
class NativePoolSelection:
    epoch: int
    rank: int
    global_indices: tuple[int, ...]
    multiplicities: tuple[int, ...]
    slot_count: int
    resident_frames: int
    full_resident: bool


class NativeMotionSampler:
    """Failure-weighted, with-replacement sampling from the complete catalogue.

    Dataset/directory/category probabilities are deliberately separate: apply
    ``SamplingWeights.apply(motion_scores())`` before calling ``draw``. GMT's
    tracking-error statistics must not be passed into these native counters.
    """

    def __init__(
        self, catalogue, *, rank=0, seed=42, device="cpu", max_motions=1024,
        max_frames=4_000_000, bin_frames=50, uniform_ratio=0.1, failure_cap=200.0,
    ):
        if not catalogue.get("motions"):
            raise ValueError("Native sampler requires a nonempty catalogue")
        if int(bin_frames) != bin_frames or bin_frames < 1:
            raise ValueError("bin_frames must be a positive integer")
        if int(max_motions) != max_motions or max_motions < 1:
            raise ValueError("max_motions must be a positive integer")
        if max_frames is not None and (int(max_frames) != max_frames or max_frames < 1):
            raise ValueError("max_frames must be a positive integer or None")
        if not math.isfinite(uniform_ratio) or not 0 <= uniform_ratio <= 1:
            raise ValueError("uniform_ratio must be within [0, 1]")
        if not math.isfinite(failure_cap) or failure_cap <= 0:
            raise ValueError("failure_cap must be finite and positive")
        if rank < 0:
            raise ValueError("rank must be nonnegative")
        self.device = torch.device(device)
        self.rank, self.seed = int(rank), int(seed)
        self.bin_frames = int(bin_frames)
        self.uniform_ratio, self.failure_cap = float(uniform_ratio), float(failure_cap)
        self.max_motions = int(max_motions)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.catalogue_hash = catalogue_digest(catalogue)
        self.num_motions = len(catalogue["motions"])
        self._lengths_cpu = [int(motion["frames"]) for motion in catalogue["motions"]]
        if min(self._lengths_cpu) < 1:
            raise ValueError("Every motion must have at least one frame")
        self._datasets = [int(motion["dataset"]) for motion in catalogue["motions"]]
        self.lengths = torch.tensor(self._lengths_cpu, dtype=torch.long, device=self.device)
        self.bin_counts = (self.lengths + self.bin_frames - 1) // self.bin_frames
        self.bin_offsets = torch.cat((self.bin_counts.new_zeros(1), self.bin_counts.cumsum(0)))
        self.num_bins = int(self.bin_offsets[-1].item())
        self.bin_motion_ids = torch.repeat_interleave(
            torch.arange(self.num_motions, device=self.device), self.bin_counts, output_size=self.num_bins,
        )
        local_bins = torch.arange(self.num_bins, device=self.device) - self.bin_offsets[self.bin_motion_ids]
        self.bin_lengths = (self.lengths[self.bin_motion_ids] - local_bins * self.bin_frames).clamp(max=self.bin_frames)
        self.bin_weights = (
            self.bin_lengths.float() / self.bin_lengths.float().mean()
            / self.bin_counts[self.bin_motion_ids].float()
        )
        # Normal tensors also work when a caller constructs this in inference_mode.
        with torch.inference_mode(False):
            self.visits = torch.ones(self.num_bins, dtype=torch.float32, device=self.device)
            self.failures = torch.ones_like(self.visits)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed((self.seed + self.rank) % (2**63))

        # A draw can contain duplicates, but each selected trajectory is loaded
        # only once. Sum the q longest DISTINCT clips to bound any such draw.
        self.slot_count = min(self.max_motions, self.num_motions)
        if self.max_frames is not None:
            ordered = sorted(self._lengths_cpu, reverse=True)
            if ordered[0] > self.max_frames:
                raise ValueError(
                    f"max_frames={self.max_frames} cannot fit the longest motion ({ordered[0]} frames); "
                    "increase the budget or split that motion offline"
                )
            total, safe = 0, 0
            for length in ordered[:self.slot_count]:
                if total + length > self.max_frames:
                    break
                total += length
                safe += 1
            self.slot_count = safe
        self.full_resident = self.slot_count == self.num_motions

    @torch.no_grad()
    def update(self, global_ids, frames, failures):
        """Attribute one control step to its old clip/frame, before any reset.

        ``failures`` excludes timeout and artificial reset. Frame numbers are
        clamped to the last actual frame, matching end-of-motion advancement.
        Repeated clip/bin identities aggregate naturally through index_add_.
        """
        ids = torch.as_tensor(global_ids, dtype=torch.long, device=self.device).reshape(-1)
        frame = torch.as_tensor(frames, dtype=torch.long, device=self.device).reshape(-1)
        failed = torch.as_tensor(failures, dtype=torch.bool, device=self.device).reshape(-1)
        if ids.shape != frame.shape or ids.shape != failed.shape:
            raise ValueError("Motion IDs, frames and failures must have matching shapes")
        if not ids.numel():
            return
        if self.device.type == "cpu" and ((ids < 0).any() or (ids >= self.num_motions).any()):
            raise ValueError("Motion ID is outside the catalogue")
        frame = frame.clamp(min=0).minimum(self.lengths[ids] - 1)
        bins = self.bin_offsets[ids] + frame // self.bin_frames
        self.visits.index_add_(0, bins, self.bin_lengths[bins].float().reciprocal())
        self.failures.index_add_(0, bins, failed.float())

    @torch.no_grad()
    def synchronize(self):
        """Average complete counters, without re-summing shared history.

        S0 gathers complete arrays and averages them. All-reduce followed by
        division is equivalent and avoids a world-size multiple of storage.
        """
        if not dist.is_available() or not dist.is_initialized():
            return
        # NCCL/Gloo worker threads may write outside inference_mode, so make an
        # ordinary temporary even when called from an inference-mode rollout.
        with torch.inference_mode(False):
            packed = torch.stack((self.visits, self.failures))
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            packed.div_(dist.get_world_size())
            self.visits.copy_(packed[0])
            self.failures.copy_(packed[1])

    @torch.no_grad()
    def motion_scores(self):
        """Return S0's normalized global motion scores, before group weights."""
        rates = self.failures.double() / self.visits.double().clamp_min(1e-12)
        rates.clamp_(max=rates.mean() * self.failure_cap)
        total = rates.sum()
        uniform = torch.full_like(rates, 1.0 / self.num_bins)
        failed = torch.where(total > 0, rates / total.clamp_min(1e-30), uniform)
        mass = ((1 - self.uniform_ratio) * failed + self.uniform_ratio * uniform) * self.bin_weights
        scores = torch.zeros(self.num_motions, dtype=mass.dtype, device=self.device)
        scores.index_add_(0, self.bin_motion_ids, mass)
        return (scores / scores.sum()).float()

    @torch.no_grad()
    def draw(self, probabilities, epoch=0):
        """Draw slots, retain their multiplicity, and load unique clips once."""
        probabilities = torch.as_tensor(probabilities, device="cpu", dtype=torch.float64).reshape(-1)
        if probabilities.numel() != self.num_motions:
            raise ValueError("One probability is required for every catalogue motion")
        if not torch.isfinite(probabilities).all() or (probabilities < 0).any() or probabilities.sum() <= 0:
            raise ValueError("Motion probabilities must be finite, nonnegative and have positive total")
        if self.full_resident:
            counts = {index: 1 for index in range(self.num_motions)}
        else:
            slots = torch.multinomial(probabilities, self.slot_count, replacement=True, generator=self.generator)
            unique, multiplicity = slots.unique(return_counts=True)
            counts = dict(zip(unique.tolist(), multiplicity.tolist(), strict=True))
        # pool_sources groups trajectories in dataset order; identities and
        # multiplicities MUST follow exactly the same ordering as the bank.
        ids = tuple(sorted(counts, key=lambda index: (self._datasets[index], index)))
        return NativePoolSelection(
            epoch=int(epoch), rank=self.rank, global_indices=ids,
            multiplicities=tuple(counts[index] for index in ids), slot_count=sum(counts.values()),
            resident_frames=sum(self._lengths_cpu[index] for index in ids), full_resident=self.full_resident,
        )

    def configuration(self):
        return {
            "catalogue_hash": self.catalogue_hash, "rank": self.rank, "seed": self.seed,
            "bin_frames": self.bin_frames, "uniform_ratio": self.uniform_ratio,
            "failure_cap": self.failure_cap, "max_motions": self.max_motions,
            "max_frames": self.max_frames,
        }

    def state_dict(self):
        return {
            "format": "s0-native-v1", "configuration": self.configuration(),
            "visits": self.visits.detach().cpu().clone(), "failures": self.failures.detach().cpu().clone(),
            "generator": self.generator.get_state().clone(),
        }

    def load_state_dict(self, state):
        """Restore a compatible sampler; callers may rebuild on incompatibility."""
        if state.get("format") != "s0-native-v1" or state.get("configuration") != self.configuration():
            raise ValueError("Native sampler checkpoint configuration differs")
        visits = torch.as_tensor(state["visits"], dtype=torch.float32, device=self.device)
        failures = torch.as_tensor(state["failures"], dtype=torch.float32, device=self.device)
        if visits.shape != self.visits.shape or failures.shape != self.failures.shape:
            raise ValueError("Native sampler checkpoint counter shapes differ")
        if not torch.isfinite(visits).all() or not torch.isfinite(failures).all() or (visits <= 0).any() or (failures < 0).any():
            raise ValueError("Native sampler checkpoint counters are invalid")
        # Validate RNG before applying anything, so a malformed checkpoint does
        # not leave partially restored counters behind.
        generator = torch.Generator(device="cpu")
        generator.set_state(torch.as_tensor(state["generator"], device="cpu", dtype=torch.uint8))
        self.visits.copy_(visits)
        self.failures.copy_(failures)
        self.generator.set_state(generator.get_state())
