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

    Stable rank shards and overlapping windows retain sampling statistics by
    global clip ID. Only environments referencing an evicted clip are reset.
    """

    def _resolve_motion_source(self):
        if self.cfg.fixed_eval_assignments and not self.cfg.play_mode:
            raise ValueError("fixed_eval_assignments requires play_mode=true")
        self.pool_rank, self.pool_world_size = coordinates()
        require_same(
            (self.cfg.motion_file, self.cfg.pool_seed, self.cfg.max_motions_per_rank,
             self.cfg.max_frames_per_rank, self.cfg.pool_interval_iterations,
             self.cfg.pool_replacement_fraction, self.cfg.pool_resume_replan,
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
        self._sampling_state_cache = {}
        self._pool_reset_env_ids = None
        self._resume_full_reset = False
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
            replacement_fraction=self.cfg.pool_replacement_fraction,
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
            "retained_clips": getattr(self, "_retained_clips", 0),
            "reset_envs": self.num_envs if self._pool_reset_env_ids is None else self._pool_reset_env_ids.numel(),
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
        if epoch == self.pool_epoch and not self._resume_full_reset:
            return False
        require_same(epoch, "rotation epoch")
        old_indices = self.pool_plan.global_indices
        self._remember_sampling_state()
        env_statistics = {
            name: getattr(self, name) for name in ("_env_bin_error_sum", "_env_bin_steps")
            if hasattr(self, name)
        }
        files, infos = self._select_pool(epoch)
        local_index = {index: local for local, index in enumerate(self.pool_plan.global_indices)}
        mapping = torch.tensor([local_index.get(index, -1) for index in old_indices], device=self.device)
        remapped = mapping[self.motion_indices]
        replaced = remapped < 0
        if self._resume_full_reset:
            replaced.fill_(True)
        self._pool_reset_env_ids = replaced.nonzero(as_tuple=False).flatten()
        self._retained_clips = len(set(old_indices) & set(self.pool_plan.global_indices))
        lengths = self._load_motion_bank(files, infos)
        self._init_motion_bins(lengths)
        self._init_motion_statistics(files, infos)
        self._restore_sampling_state()
        for name, old in env_statistics.items():
            new = getattr(self, name)
            width = min(old.shape[1], new.shape[1])
            new[~replaced, :width] = old[~replaced, :width]
        self.pool_epoch = epoch
        self._pool_reset_pending = True
        self._resume_full_reset = False
        self.motion_indices.copy_(remapped.clamp(min=0))
        for name in ("time_steps", "start_time_steps", "_episode_start_frames", "_ep_metric_steps"):
            getattr(self, name)[replaced] = 0
        self._last_jitter_global_step[replaced] = -100000
        for metric in self.metrics.values():
            metric[replaced] = 0
        self._refresh_motion_cache()
        return True

    _clip_statistics = (
        "motion_avg_survival_time", "motion_assigned_counts", "motion_fail_counts", "motion_sample_counts",
        "motion_avg_tracking_error", "motion_tracking_steps", "bin_failed_counts", "bin_total_counts",
        "bin_start_counts", "bin_tracking_error", "bin_tracking_steps", "_current_bin_failed", "_current_bin_total",
    )

    def _remember_sampling_state(self):
        # One device-to-host transfer per statistic, not one per clip.
        values = {name: getattr(self, name).detach().cpu() for name in self._clip_statistics
                  if hasattr(self, name)}
        counts = self.bin_counts.cpu().tolist()
        for local, global_id in enumerate(self.pool_plan.global_indices):
            self._sampling_state_cache[global_id] = {
                name: (value[local, :counts[local]] if value.ndim == 2 else value[local]).clone()
                for name, value in values.items()
            }

    def _restore_sampling_state(self):
        # Stage on CPU and upload in bulk; unseen clips retain their zero prior.
        values = {name: torch.zeros_like(getattr(self, name), device="cpu")
                  for name in self._clip_statistics if hasattr(self, name)}
        for local, global_id in enumerate(self.pool_plan.global_indices):
            for name, value in self._sampling_state_cache.get(global_id, {}).items():
                if name not in values:
                    continue
                if values[name].ndim == 2:
                    values[name][local, :value.numel()] = value
                else:
                    values[name][local] = value
        for name, value in values.items():
            getattr(self, name).copy_(value)

    def _update_bin_failed_counts(self, env_ids):
        if not self._pool_reset_pending:
            super()._update_bin_failed_counts(env_ids)

    def _assign_motion(self, env_ids):
        if not self.cfg.fixed_eval_assignments:
            return super()._assign_motion(env_ids)
        # Every fixed-evaluation clip has equal, stable environment coverage;
        # failing clips cannot disappear due to adaptive/time-weighted sampling.
        self.motion_indices[env_ids] = env_ids % self.num_motions
        self.time_steps[env_ids] = 0

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        self._pool_reset_pending = False
        return result

    def after_external_reset(self, env_ids=None):
        # env.reset() forwards simulator state but does not advance the command.
        # Refresh references NOW so the next reward/termination uses the new clip.
        self._refresh_relative_body_poses(env_ids)

    def sampling_checkpoint_state(self):
        self._remember_sampling_state()
        ids = sorted(self._sampling_state_cache)
        counts = [self._sampling_state_cache[index]["bin_failed_counts"].numel() for index in ids]
        # Store a few packed tensors, not tens of thousands of tiny ZIP tensor
        # records. Ragged bins avoid padding every short clip to a long outlier.
        statistics = {
            name: torch.cat([self._sampling_state_cache[index][name].reshape(-1) for index in ids])
            for name in self._sampling_state_cache[ids[0]]
        }
        return {"rank": self.pool_rank, "contract": self.pool_checkpoint_state(),
                "format": "ragged-v1", "global_ids": ids, "bin_counts": counts, "statistics": statistics}

    def restore_sampling_checkpoint(self, state):
        if state["rank"] != self.pool_rank or state["contract"] != self.pool_checkpoint_state():
            raise ValueError("Sampling sidecar does not match this rank's motion pool")
        if state.get("format") != "ragged-v1":
            raise ValueError("Unsupported sampling sidecar format")
        self._sampling_state_cache = {}
        offset = 0
        for local, (global_id, count) in enumerate(zip(state["global_ids"], state["bin_counts"], strict=True)):
            self._sampling_state_cache[global_id] = {
                name: (value[offset:offset + count] if getattr(self, name).ndim == 2 else value[local])
                for name, value in state["statistics"].items()
            }
            offset += count
        self._restore_sampling_state()

    def mark_resumed(self):
        # Simulator state is not checkpointed. Reconstruct the desired window
        # before collecting the first resumed rollout, even within epoch zero.
        self._resume_full_reset = True

    def pool_checkpoint_state(self):
        # Shared contract only: rank 0's local indices must never be restored on
        # every rank. The iteration regenerates each rank's own deterministic pool.
        return {
            "version": 2,
            "catalogue_hash": self.catalogue_hash, "world_size": self.pool_world_size,
            "seed": self.cfg.pool_seed, "interval": self.cfg.pool_interval_iterations,
            "max_motions": self.cfg.max_motions_per_rank, "max_frames": self.cfg.max_frames_per_rank,
            "replacement_fraction": self.cfg.pool_replacement_fraction,
            "bin_duration_s": self.cfg.adaptive_bin_duration_s,
            "tracking_statistics": self._tracking_sampling_enabled,
        }

    def validate_pool_checkpoint(self, state):
        if state != self.pool_checkpoint_state():
            if not self.cfg.pool_resume_replan:
                raise ValueError("Motion pool checkpoint contract differs; explicitly set pool_resume_replan=true "
                                 "to retain model/optimizer and rebuild motion/sampling state")
            if state.get("catalogue_hash") != self.catalogue_hash:
                raise ValueError("Pool replan requires the same catalogue; start a new experiment for new data")
            print("[MotionPool] Explicit resume replan: retaining model/optimizer; rebuilding rank pools and sampling state")
            return False
        return True


@configclass
class PooledMotionCommandCfg(MotionCommandCfg):
    class_type: type = PooledMotionCommand
    # JSON index via motion_file avoids rescanning CPFS on every launch. An NPZ,
    # directory or existing GMT YAML is also accepted (rank 0 builds metadata).
    motion_data_root: str | None = None
    max_motions_per_rank: int = 1024
    max_frames_per_rank: int | None = 4_000_000
    pool_interval_iterations: int = 500
    pool_replacement_fraction: float = 0.25
    pool_resume_replan: bool = False
    fixed_eval_assignments: bool = False
    pool_seed: int = 42  # Must be identical on all ranks; separate from env seed.
    load_stagger_seconds: float = 0.0
