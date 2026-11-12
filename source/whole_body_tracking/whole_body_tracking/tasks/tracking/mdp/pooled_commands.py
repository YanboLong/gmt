"""Sonic v1: S0-style catalogue, bounded per-rank pools and coverage rotation."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from isaaclab.utils import configclass

from whole_body_tracking.utils.distributed import all_rank_call, coordinates, rank_zero_call, require_same
from whole_body_tracking.utils.motion_catalog import catalogue_digest, load_catalogue, pool_sources, write_catalogue
from whole_body_tracking.utils.motion_pool import build_motion_pool_plan

from .commands import MotionCommand, MotionCommandCfg


class PooledMotionCommand(MotionCommand):
    """Pool changes are invoked by the runner only between complete rollouts.

    Adaptive clip/bin statistics are pool-local and reset on rotation, like a
    newly loaded S0 working set. This port does not enable S0 v2 hybrid replay.
    """

    def _resolve_motion_source(self):
        self.pool_rank, self.pool_world_size = coordinates()
        require_same(
            (self.cfg.motion_file, self.cfg.pool_seed, self.cfg.max_motions_per_rank,
             self.cfg.max_frames_per_rank, self.cfg.pool_interval_iterations,
             self.cfg.motion_data_root, self._env.cfg.decimation * self._env.cfg.sim.dt),
            "motion pool configuration",
        )
        self.catalogue = rank_zero_call(
            lambda: load_catalogue(self.cfg.motion_file, data_root=self.cfg.motion_data_root)
        )
        # No remote stat()/directory traversal here: validate only resident files.
        self.catalogue_hash = catalogue_digest(self.catalogue)
        log_dir = getattr(self._env.cfg, "log_dir", None)
        if log_dir:
            # Playback can select a new dataset inside the training run's log
            # directory. Keep its catalogue separate from the training snapshot.
            snapshot = Path(log_dir) / "motion_pools" / f"catalogue_{self.catalogue_hash}.json"
            if not rank_zero_call(snapshot.exists):
                rank_zero_call(lambda: write_catalogue(self.catalogue, snapshot))
        self.pool_epoch = 0
        self._pool_reset_pending = False
        fps = 1.0 / (self._env.cfg.decimation * self._env.cfg.sim.dt)
        if self.cfg.pool_interval_iterations <= 0 or self.cfg.load_stagger_seconds < 0:
            raise ValueError("Pool interval must be positive and load stagger non-negative")
        for motion in self.catalogue["motions"]:
            if not math.isclose(motion["fps"], fps, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError(f"{motion['path']}: {motion['fps']} FPS != control rate {fps}; resample offline")
        return self._select_pool(0)

    def _select_pool(self, epoch):
        motions = self.catalogue["motions"]
        self.pool_plan = build_motion_pool_plan(
            [motion["dataset"] for motion in motions],
            max_motions_per_rank=self.cfg.max_motions_per_rank,
            max_frames_per_rank=self.cfg.max_frames_per_rank,
            motion_lengths=[motion["frames"] for motion in motions],
            motion_keys=[motion["path"] for motion in motions],
            epoch=epoch, rank=self.pool_rank, world_size=self.pool_world_size, seed=self.cfg.pool_seed,
        )
        self._resident_metadata = {
            str(Path(self.catalogue["root"]) / motions[index]["path"]): motions[index]
            for index in self.pool_plan.global_indices
        }
        return pool_sources(self.catalogue, self.pool_plan.global_indices)

    def _load_motion_file(self, motion_file):
        metadata = self._resident_metadata[motion_file]
        if Path(motion_file).stat().st_size != metadata["size_bytes"]:
            raise ValueError(f"Motion changed since indexing: {motion_file}; rebuild the index")
        loader = super()._load_motion_file(motion_file)
        if loader.time_step_total != metadata["frames"] or not math.isclose(loader.fps, metadata["fps"]):
            raise ValueError(f"Stale motion index for {motion_file}; rebuild the index")
        return loader

    def _load_motion_bank(self, motion_files, folder_infos):
        def load():
            time.sleep(int(os.environ.get("LOCAL_RANK", "0")) * self.cfg.load_stagger_seconds)
            # Release both the bank and its slice views BEFORE uploading the next
            # pool. Otherwise a rotation needs twice the configured GPU budget.
            if hasattr(self, "motion_loaders"):
                self.motion_loaders.clear()
                self.motion_tensors.clear()
            return super(PooledMotionCommand, self)._load_motion_bank(motion_files, folder_infos)

        started = time.perf_counter()
        lengths = all_rank_call(load)
        self._last_pool_load_seconds = time.perf_counter() - started
        all_rank_call(self._write_pool_receipt)
        return lengths

    def _write_pool_receipt(self):
        receipt = {
            **asdict(self.pool_plan), "catalogue_hash": self.catalogue_hash,
            "resident_frames": int(self.motion_lengths.sum().item()),
            "resident_bytes": sum(t.numel() * t.element_size() for t in self.motion_tensors.values()),
            "load_seconds": self._last_pool_load_seconds,
        }
        print(f"[MotionPool] rank={self.pool_rank} epoch={self.pool_plan.epoch} "
              f"clips={self.num_motions} frames={receipt['resident_frames']} "
              f"coverage_epochs={self.pool_plan.coverage_epochs} load_s={self._last_pool_load_seconds:.2f}", flush=True)
        log_dir = getattr(self._env.cfg, "log_dir", None)
        if log_dir:
            folder = Path(log_dir) / "motion_pools"
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"rank_{self.pool_rank:05d}.jsonl").open("a") as stream:
                stream.write(json.dumps(receipt) + "\n")

    @torch.inference_mode()
    def prepare_iteration(self, iteration):
        """Return True when the runner must discard old observations and reset."""
        if self.cfg.play_mode:
            return False
        epoch = iteration // self.cfg.pool_interval_iterations
        if epoch == self.pool_epoch:
            return False
        require_same(epoch, "rotation epoch")
        files, infos = self._select_pool(epoch)
        lengths = self._load_motion_bank(files, infos)
        self._init_motion_bins(lengths)
        self._init_motion_statistics(files, infos)
        self.pool_epoch = epoch
        self._pool_reset_pending = True
        self.motion_indices.zero_()
        self.time_steps.zero_()
        self.start_time_steps.zero_()
        self._episode_start_frames.zero_()
        self._ep_metric_steps.zero_()
        self._last_jitter_global_step.fill_(-100000)
        for metric in self.metrics.values():
            metric.zero_()
        self._refresh_motion_cache()
        return True

    def _update_bin_failed_counts(self, env_ids):
        if not self._pool_reset_pending:
            super()._update_bin_failed_counts(env_ids)

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        self._pool_reset_pending = False
        return result

    def pool_checkpoint_state(self):
        # Shared contract only: rank 0's local indices must never be restored on
        # every rank. The iteration regenerates each rank's own deterministic pool.
        return {
            "catalogue_hash": self.catalogue_hash, "world_size": self.pool_world_size,
            "seed": self.cfg.pool_seed, "interval": self.cfg.pool_interval_iterations,
            "max_motions": self.cfg.max_motions_per_rank, "max_frames": self.cfg.max_frames_per_rank,
        }

    def validate_pool_checkpoint(self, state):
        if state != self.pool_checkpoint_state():
            raise ValueError("Motion pool checkpoint contract differs (catalogue, topology, seed or budget)")


@configclass
class PooledMotionCommandCfg(MotionCommandCfg):
    class_type: type = PooledMotionCommand
    # JSON index via motion_file avoids rescanning CPFS on every launch. An NPZ,
    # directory or existing GMT YAML is also accepted (rank 0 builds metadata).
    motion_data_root: str | None = None
    max_motions_per_rank: int = 1024
    max_frames_per_rank: int | None = 1_000_000
    pool_interval_iterations: int = 500
    pool_seed: int = 42  # Must be identical on all ranks; separate from env seed.
    load_stagger_seconds: float = 0.0
