"""Deterministic distributed rotation of bounded MotionLib working sets.

The full motion catalogue can be much larger than the GPU-resident MotionLib
working set.  This module selects a bounded set for every rank and epoch while
guaranteeing clip-level coverage before the selection wraps around.

Ported from LHM-Robot/S0/gear_sonic/utils/motion_lib/motion_pool_rotation.py.
GMT bounds frames with sums of the longest selected-count clips, and supports
overlapping windows within stable rank shards for gradual replacement.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Sequence


@dataclass(frozen=True)
class MotionPoolPlan:
    """One rank's deterministic working set for a rotation epoch."""

    epoch: int
    rank: int
    world_size: int
    global_indices: tuple[int, ...]
    per_dataset_counts: dict[int, int]
    per_dataset_pool_sizes: dict[int, int]
    coverage_epochs: int
    catalogue_hash: str
    plan_hash: str
    replacement_counts: dict[int, int]


def _stable_seed(seed: int, *parts: object) -> int:
    payload = ":".join(str(item) for item in (seed, *parts))
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")


def _largest_remainder_quotas(group_sizes: dict[int, int], budget: int) -> dict[int, int]:
    """Allocate a per-rank budget proportionally, with one slot per dataset."""
    nonempty = {key: value for key, value in group_sizes.items() if value > 0}
    if not nonempty:
        raise ValueError("The eligible motion catalogue is empty")
    if budget < len(nonempty):
        raise ValueError(f"max_motions_per_rank={budget} cannot cover {len(nonempty)} datasets")

    quotas = {key: 1 for key in nonempty}
    remaining = budget - len(nonempty)
    total = sum(nonempty.values())
    exact = {key: remaining * size / total for key, size in nonempty.items()}
    floors = {key: int(math.floor(value)) for key, value in exact.items()}
    for key, value in floors.items():
        quotas[key] += value
    left = remaining - sum(floors.values())
    order = sorted(nonempty, key=lambda key: (-(exact[key] - floors[key]), key))
    for key in order[:left]:
        quotas[key] += 1
    return quotas


def _cyclic_distributed_slice(
    candidates: Sequence[int],
    *,
    count: int,
    epoch: int,
    rank: int,
    world_size: int,
    seed: int,
    group_key: object,
) -> tuple[int, ...]:
    """Take a rank-local slice from a stable shuffled infinite catalogue.

    The global cursor advances by ``world_size * count`` per epoch.  Therefore
    no clip repeats globally until that dataset leaf has been traversed.  Once a
    small leaf wraps, overlap across ranks is unavoidable, but each rank remains
    duplicate-free as long as ``count <= len(candidates)``.
    """
    if count <= 0:
        return ()
    if count > len(candidates):
        raise ValueError(f"Per-rank quota {count} exceeds group {group_key!r} size {len(candidates)}")
    shuffled = list(candidates)
    random.Random(_stable_seed(seed, group_key)).shuffle(shuffled)
    start = (epoch * world_size * count + rank * count) % len(shuffled)
    return tuple(shuffled[(start + offset) % len(shuffled)] for offset in range(count))


def build_motion_pool_plan(
    motion_dataset_ids: Sequence[int],
    *,
    max_motions_per_rank: int,
    epoch: int,
    rank: int,
    world_size: int,
    seed: int,
    eligible_indices: Sequence[int] | None = None,
    motion_keys: Sequence[str] | None = None,
    motion_lengths: Sequence[int] | None = None,
    max_frames_per_rank: int | None = None,
    replacement_fraction: float = 1.0,
) -> MotionPoolPlan:
    """Build a dataset-stratified, deterministic, no-replacement pool plan."""
    if max_motions_per_rank <= 0:
        raise ValueError("max_motions_per_rank must be positive")
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    if not 0 < replacement_fraction <= 1:
        raise ValueError("replacement_fraction must be in (0, 1]")
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError(f"Invalid distributed coordinates rank={rank}, world_size={world_size}")
    if motion_keys is not None and len(motion_keys) != len(motion_dataset_ids):
        raise ValueError("motion_keys and motion_dataset_ids must have equal length")

    if eligible_indices is None:
        eligible = tuple(range(len(motion_dataset_ids)))
    else:
        eligible = tuple(int(index) for index in eligible_indices)
    if not eligible:
        raise ValueError("eligible_indices cannot be empty")
    if len(set(eligible)) != len(eligible):
        raise ValueError("eligible_indices must not contain duplicates")
    if min(eligible) < 0 or max(eligible) >= len(motion_dataset_ids):
        raise IndexError("eligible_indices contains an out-of-range motion index")

    groups: dict[int, list[int]] = defaultdict(list)
    for global_index in eligible:
        groups[int(motion_dataset_ids[global_index])].append(global_index)
    budget = min(max_motions_per_rank, len(eligible))
    quotas = _largest_remainder_quotas(
        {dataset_id: len(indices) for dataset_id, indices in groups.items()}, budget
    )

    # A dataset smaller than its proportional per-rank quota cannot be unique on
    # that rank.  Cap it and redistribute the spare slots to leaves with room.
    spare = 0
    for dataset_id in sorted(quotas):
        capped = min(quotas[dataset_id], len(groups[dataset_id]))
        spare += quotas[dataset_id] - capped
        quotas[dataset_id] = capped
    while spare:
        candidates = [key for key in sorted(quotas) if quotas[key] < len(groups[key])]
        if not candidates:
            break
        for dataset_id in candidates:
            if not spare:
                break
            quotas[dataset_id] += 1
            spare -= 1

    if max_frames_per_rank is not None:
        if max_frames_per_rank <= 0 or motion_lengths is None or len(motion_lengths) != len(motion_dataset_ids):
            raise ValueError("A positive frame budget requires one length per catalogue entry")
        if any(int(motion_lengths[i]) <= 0 for i in eligible):
            raise ValueError("Motion lengths must be positive")
        # Bound ANY selection of q clips by the sum of the q longest, rather
        # than charging every clip as if it were the single longest outlier.
        ceilings = {}
        for key, indices in groups.items():
            cumulative = [0]
            for length in sorted((int(motion_lengths[i]) for i in indices), reverse=True):
                cumulative.append(cumulative[-1] + length)
            ceilings[key] = cumulative
        if sum(values[1] for values in ceilings.values()) > max_frames_per_rank:
            raise ValueError(
                f"max_frames_per_rank={max_frames_per_rank} cannot fit one longest clip per dataset "
                f"({sum(values[1] for values in ceilings.values())} frames); increase the budget or split long clips"
            )
        # Fixed quotas keep S0's cursor progression independent of epoch and rank.
        # Simply truncating a selected pool would silently skip clips forever.
        while sum(ceilings[key][quotas[key]] for key in quotas) > max_frames_per_rank:
            budget -= 1
            quotas = _largest_remainder_quotas({key: len(value) for key, value in groups.items()}, budget)
            quotas = {key: min(value, len(groups[key])) for key, value in quotas.items()}

    selected: list[int] = []
    replacements = {}
    coverage = []
    for dataset_id in sorted(groups):
        count = quotas[dataset_id]
        stride = max(1, math.ceil(count * replacement_fraction))
        replacements[dataset_id] = stride
        if replacement_fraction < 1:
            shuffled = list(groups[dataset_id])
            random.Random(_stable_seed(seed, dataset_id)).shuffle(shuffled)
            # Large leaves have disjoint rank shards. For tiny leaves the
            # configured per-rank pool may require replication, as in S0.
            shard = shuffled[rank::world_size]
            min_shard_size = len(shuffled) // world_size
            if min_shard_size < count:
                shard = shuffled
                offset = rank * count
                largest_shard = len(shuffled)
            else:
                offset = 0
                largest_shard = math.ceil(len(shuffled) / world_size)
            start = (offset + epoch * stride) % len(shard)
            selected.extend(shard[(start + j) % len(shard)] for j in range(count))
            coverage.append(1 + math.ceil(max(0, largest_shard - count) / stride))
            continue
        selected.extend(
            _cyclic_distributed_slice(
                groups[dataset_id],
                count=quotas[dataset_id],
                epoch=epoch,
                rank=rank,
                world_size=world_size,
                seed=seed,
                group_key=dataset_id,
            )
        )
        coverage.append(math.ceil(len(groups[dataset_id]) / (world_size * count)))
    if len(selected) != len(set(selected)):
        raise AssertionError("A rank-local motion pool must not contain duplicates")

    catalogue_payload = [
        (index, int(motion_dataset_ids[index]), motion_keys[index] if motion_keys else None) for index in eligible
    ]
    catalogue_hash = hashlib.sha256(json.dumps(catalogue_payload, separators=(",", ":")).encode()).hexdigest()
    plan_payload = {
        "epoch": epoch,
        "rank": rank,
        "world_size": world_size,
        "global_indices": selected,
        "catalogue_hash": catalogue_hash,
        "replacement_fraction": replacement_fraction,
    }
    plan_hash = hashlib.sha256(
        json.dumps(plan_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    coverage_epochs = max(coverage)
    return MotionPoolPlan(
        epoch=epoch,
        rank=rank,
        world_size=world_size,
        global_indices=tuple(selected),
        per_dataset_counts=dict(quotas),
        per_dataset_pool_sizes={key: len(value) for key, value in groups.items()},
        coverage_epochs=coverage_epochs,
        catalogue_hash=catalogue_hash,
        plan_hash=plan_hash,
        replacement_counts=replacements,
    )


def cumulative_coverage(
    motion_dataset_ids: Sequence[int],
    *,
    max_motions_per_rank: int,
    through_epoch: int,
    world_size: int,
    seed: int,
    eligible_indices: Sequence[int] | None = None,
    motion_keys: Sequence[str] | None = None,
) -> tuple[int, int]:
    """Return deterministic global unique coverage through an inclusive epoch."""
    covered: set[int] = set()
    for epoch in range(through_epoch + 1):
        for rank in range(world_size):
            plan = build_motion_pool_plan(
                motion_dataset_ids,
                max_motions_per_rank=max_motions_per_rank,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
                seed=seed,
                eligible_indices=eligible_indices,
                motion_keys=motion_keys,
            )
            covered.update(plan.global_indices)
    total = len(motion_dataset_ids) if eligible_indices is None else len(eligible_indices)
    return len(covered), total
