"""Sonic v1: S0 native catalogue sampling with bounded, deduplicated motion banks."""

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
from whole_body_tracking.utils.motion_config import read_data_config
from whole_body_tracking.utils.motion_pool import build_motion_pool_plan
from whole_body_tracking.utils.native_motion_sampler import NativeMotionSampler, NativePoolSelection
from whole_body_tracking.utils.motion_sampling_weights import SamplingWeights
from whole_body_tracking.utils.storage_safety import optional_output, storage_guard

from .commands import MotionCommand, MotionCommandCfg


class PooledMotionCommand(MotionCommand):
    """Pool changes are invoked by the runner only between complete rollouts.

    Native mode draws independently across ranks and resets all environments.
    GMT clip/bin statistics are cached by unique catalogue ID across evictions.
    The old coverage planner remains available for reproducing older experiments.
    """

    def _resolve_motion_source(self):
        self._native_enabled = self.cfg.pool_sampling_strategy == "s0_native"
        if self.cfg.pool_sampling_strategy not in {"s0_native", "coverage"}:
            raise ValueError("pool_sampling_strategy must be s0_native or coverage")
        if self.cfg.fixed_eval_assignments and not self.cfg.play_mode:
            raise ValueError("fixed_eval_assignments requires play_mode=true")
        self.pool_rank, self.pool_world_size = coordinates()
        require_same(
            (self.cfg.motion_file, self.cfg.pool_seed, self.cfg.max_motions_per_rank,
             self.cfg.max_frames_per_rank, self.cfg.pool_interval_iterations,
             self.cfg.pool_replacement_fraction, self.cfg.pool_resume_replan,
             self.cfg.pool_sampling_strategy, self.cfg.native_sync_interval_iterations,
             self.cfg.native_bin_frames, self.cfg.native_uniform_ratio, self.cfg.native_failure_cap,
             self.cfg.motion_data_root, self._env.cfg.decimation * self._env.cfg.sim.dt),
            "motion pool configuration",
        )
        self.catalogue = rank_zero_call(
            lambda: load_catalogue(self.cfg.motion_file, data_root=self.cfg.motion_data_root)
        )
        # No remote stat()/directory traversal here: validate only resident files.
        self.catalogue_hash = catalogue_digest(self.catalogue)
        if self._native_enabled:
            def sampling_weights():
                unified = read_data_config(self.cfg.motion_file)
                if unified is not None and self.cfg.sampling_config:
                    raise ValueError("Indexed data YAML already contains weights; omit sampling_config")
                source = self.cfg.motion_file if unified is not None else self.cfg.sampling_config
                return SamplingWeights(self.catalogue, source, device=self.device)

            self.sampling_weights = all_rank_call(
                sampling_weights)
            require_same(self.sampling_weights.config_digest, "sampling weights")
            # Lifetime counters must retain unit increments beyond float32's 2**24 limit.
            self._sampling_draw_counts = torch.zeros(
                len(self.sampling_weights.bucket_names), device=self.device, dtype=torch.int64)
            self._sampling_step_counts = torch.zeros_like(self._sampling_draw_counts)
            if self.cfg.native_sync_interval_iterations <= 0:
                raise ValueError("native_sync_interval_iterations must be positive")
            self.native_sampler = all_rank_call(lambda: NativeMotionSampler(
                self.catalogue, rank=self.pool_rank, seed=self.cfg.pool_seed, device=self.device,
                max_motions=self.cfg.max_motions_per_rank, max_frames=self.cfg.max_frames_per_rank,
                bin_frames=self.cfg.native_bin_frames, uniform_ratio=self.cfg.native_uniform_ratio,
                failure_cap=self.cfg.native_failure_cap))
            self._last_sampler_sync_iteration = 0
            self._restored_native_selection = None
        log_dir = getattr(self._env.cfg, "log_dir", None)
        if log_dir:
            # Playback can select a new dataset inside the training run's log
            # directory. Keep its catalogue separate from the training snapshot.
            snapshot = Path(log_dir) / "motion_pools" / f"catalogue_{self.catalogue_hash}.json"
            if not rank_zero_call(snapshot.exists):
                rank_zero_call(lambda: storage_guard(log_dir).run(
                    "catalogue snapshot", lambda: write_catalogue(self.catalogue, snapshot)))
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
        if self._native_enabled:
            probabilities = self.sampling_weights.apply(self.native_sampler.motion_scores())
            self.pool_plan = self.native_sampler.draw(probabilities, epoch=epoch)
            self._set_native_selection(self.pool_plan)
            return pool_sources(self.catalogue, self.pool_plan.global_indices,
                                dataset_weights=self.sampling_weights.dataset_prior_weights)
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

    def _set_native_selection(self, selection):
        self.pool_plan = selection
        motions = self.catalogue["motions"]
        self._resident_metadata = {
            str(Path(self.catalogue["root"]) / motions[i]["path"]): motions[i]
            for i in selection.global_indices}
        self._resident_global_ids = torch.tensor(selection.global_indices, device=self.device, dtype=torch.long)
        self._resident_multiplicities = torch.tensor(selection.multiplicities, device=self.device, dtype=torch.float32)
        self._resident_step_counts = torch.zeros(len(selection.global_indices), device=self.device)

    def _clip_sampling_terms(self):
        terms = super()._clip_sampling_terms()
        if self._native_enabled:
            # Retain GMT's exact warmup/floor/normalized-difficulty mixture;
            # apply multiplicity once, then fix the conditional group masses.
            raw = terms["weights"] * self._resident_multiplicities
            terms["weights"] = self.sampling_weights.apply(raw, self._resident_global_ids)
        return terms

    def sampling_step_snapshot(self):
        if not self._native_enabled or self.cfg.play_mode:
            return None
        local = self.motion_indices.clone()
        return local, self._resident_global_ids[local], self.time_steps.clone()

    def record_sampling_step(self, snapshot, terminated):
        local, global_ids, frames = snapshot
        self.native_sampler.update(global_ids, frames, terminated)
        self._resident_step_counts.index_add_(0, local, torch.ones_like(local, dtype=torch.float32))
        self._sampling_step_counts.index_add_(0, self.sampling_weights.bucket_ids[global_ids],
                                              torch.ones_like(local, dtype=torch.int64))

    def sampling_metrics(self):
        if not self._native_enabled:
            return {}
        buckets = self.sampling_weights.bucket_ids[self._resident_global_ids]
        weights = self._clip_sampling_terms()["weights"]
        with torch.inference_mode(False):
            probabilities = weights.new_zeros(len(self.sampling_weights.bucket_names)).index_add_(0, buckets, weights)
            # Keep integer sums separate from floating-point probability averages.
            # These ordinary temporary tensors are safe for collective worker threads
            # and must not overwrite the per-rank cumulative history.
            counts = torch.stack((self._sampling_draw_counts, self._sampling_step_counts))
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(probabilities)
                torch.distributed.all_reduce(counts)
                probabilities /= self.pool_world_size
        values = (probabilities.cpu().tolist(), *counts.cpu().tolist())
        metrics = {}
        for i, name in enumerate(self.sampling_weights.bucket_names):
            for field, row in zip(("probability", "draws", "steps"), values):
                metrics[f"Sampling/{name}/{field}"] = row[i]
        sources = self.sampling_weights.bucket_sources.cpu().tolist()
        targets = self.sampling_weights.source_weights.cpu().tolist()
        for source, name in enumerate(self.sampling_weights.source_names):
            metrics[f"Sampling/{name}/target"] = targets[source]
            for field, row in zip(("probability", "draws", "steps"), values):
                metrics[f"Sampling/{name}/{field}"] = sum(row[i] for i, s in enumerate(sources) if s == source)
        return metrics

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

    @optional_output
    def _write_pool_receipt(self):
        receipt = {
            **asdict(self.pool_plan), "catalogue_hash": self.catalogue_hash,
            "resident_frames": int(self.motion_lengths.sum().item()),
            "resident_bytes": sum(t.numel() * t.element_size() for t in self.motion_tensors.values()),
            "load_seconds": self._last_pool_load_seconds,
            "retained_clips": getattr(self, "_retained_clips", 0),
            "reset_envs": self.num_envs if self._pool_reset_env_ids is None else self._pool_reset_env_ids.numel(),
        }
        if self._native_enabled:
            receipt["sampling"] = self.sampling_weights.diagnostics(
                self.motion_sample_weights * self._resident_multiplicities, self._resident_global_ids)
        print(f"[MotionPool] rank={self.pool_rank} epoch={self.pool_plan.epoch} "
              f"clips={self.num_motions} frames={receipt['resident_frames']} "
              f"strategy={self.cfg.pool_sampling_strategy} load_s={self._last_pool_load_seconds:.2f}", flush=True)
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
        if self._native_enabled:
            return self._prepare_native_iteration(iteration)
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

    def _prepare_native_iteration(self, iteration):
        # Counts represent all completed simulation steps before this iteration.
        if (iteration > 0 and iteration % self.cfg.native_sync_interval_iterations == 0
                and iteration != self._last_sampler_sync_iteration):
            self.native_sampler.synchronize()
            self._last_sampler_sync_iteration = iteration
        epoch = iteration // self.cfg.pool_interval_iterations
        if (epoch == self.pool_epoch or self.native_sampler.full_resident) and not self._resume_full_reset:
            return False
        require_same(epoch, "native pool epoch")
        if not self._resume_full_reset:
            # A pool boundary is an artificial truncation, not a failed episode.
            # Preserve useful tracking observations without lowering survival.
            self._flush_tracking_error(self._all_env_ids, self.motion_indices,
                                       torch.ones(self.num_envs, device=self.device, dtype=torch.bool))
            self._remember_sampling_state()
        old_ids = set(self.pool_plan.global_indices)
        restored = self._restored_native_selection
        if restored is not None and (restored.epoch == epoch or self.native_sampler.full_resident):
            self._set_native_selection(restored)
            files, infos = pool_sources(self.catalogue, restored.global_indices,
                                        dataset_weights=self.sampling_weights.dataset_prior_weights)
        else:
            files, infos = self._select_pool(epoch)
        self._restored_native_selection = None
        self._pool_reset_env_ids = None  # full reset also clears observation histories
        self._retained_clips = len(old_ids & set(self.pool_plan.global_indices))
        lengths = self._load_motion_bank(files, infos)
        self._init_motion_bins(lengths)
        self._init_motion_statistics(files, infos)
        self._restore_sampling_state()
        self.pool_epoch = epoch
        self._pool_reset_pending = True
        self._resume_full_reset = False
        self.motion_indices.zero_()
        for name in ("time_steps", "start_time_steps", "_episode_start_frames", "_ep_metric_steps"):
            getattr(self, name).zero_()
        self._last_jitter_global_step.fill_(-100000)
        for metric in self.metrics.values():
            metric.zero_()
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
            result = super()._assign_motion(env_ids)
            if self._native_enabled and len(env_ids):
                global_ids = self._resident_global_ids[self.motion_indices[env_ids]]
                self._sampling_draw_counts.index_add_(0, self.sampling_weights.bucket_ids[global_ids],
                                                      torch.ones_like(global_ids, dtype=torch.int64))
            return result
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
        state = {"rank": self.pool_rank, "contract": self.pool_checkpoint_state(),
                "format": "ragged-v1", "global_ids": ids, "bin_counts": counts, "statistics": statistics}
        if self._native_enabled:
            state.update(format="native-ragged-v1", native=self.native_sampler.state_dict(),
                         selection=asdict(self.pool_plan), last_sync=self._last_sampler_sync_iteration,
                         draws=self._sampling_draw_counts.cpu().clone(), steps=self._sampling_step_counts.cpu().clone())
        return state

    def restore_sampling_checkpoint(self, state):
        if state["rank"] != self.pool_rank or state["contract"] != self.pool_checkpoint_state():
            raise ValueError("Sampling sidecar does not match this rank's motion pool")
        expected_format = "native-ragged-v1" if self._native_enabled else "ragged-v1"
        if state.get("format") != expected_format:
            raise ValueError("Unsupported sampling sidecar format")
        if self._native_enabled:
            self.native_sampler.load_state_dict(state["native"])
            self._restored_native_selection = NativePoolSelection(**state["selection"])
            self._last_sampler_sync_iteration = state["last_sync"]
            # copy_ also accepts legacy float32 counters without changing the
            # destination dtype or sampler contract. Previously lost increments
            # cannot be reconstructed; subsequent increments are exact integers.
            self._sampling_draw_counts.copy_(state["draws"])
            self._sampling_step_counts.copy_(state["steps"])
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

    def rebuild_sampling_state(self):
        """Permit new data or missing/incompatible sidecars without losing PPO state."""
        if not self._native_enabled:
            raise ValueError("Only native pools support automatic sampling-state rebuild")
        self.native_sampler = NativeMotionSampler(
            self.catalogue, rank=self.pool_rank, seed=self.cfg.pool_seed, device=self.device,
            max_motions=self.cfg.max_motions_per_rank, max_frames=self.cfg.max_frames_per_rank,
            bin_frames=self.cfg.native_bin_frames, uniform_ratio=self.cfg.native_uniform_ratio,
            failure_cap=self.cfg.native_failure_cap)
        self._sampling_state_cache = {}
        self._restored_native_selection = None
        self._last_sampler_sync_iteration = 0
        self._sampling_draw_counts.zero_()
        self._sampling_step_counts.zero_()
        self._resume_full_reset = True

    def pool_checkpoint_state(self):
        # Shared contract only: rank 0's local indices must never be restored on
        # every rank. The iteration regenerates each rank's own deterministic pool.
        if self._native_enabled:
            return {
                "version": 3, "strategy": "s0_native", "catalogue_hash": self.catalogue_hash,
                "sampling_hash": self.sampling_weights.config_digest, "world_size": self.pool_world_size,
                "seed": self.cfg.pool_seed, "interval": self.cfg.pool_interval_iterations,
                "sync_interval": self.cfg.native_sync_interval_iterations,
                "native_config": {k: v for k, v in self.native_sampler.configuration().items() if k != "rank"},
                "bin_duration_s": self.cfg.adaptive_bin_duration_s,
                "random_bin_start": self.cfg.adaptive_random_start_within_bin,
                "tracking_statistics": self._tracking_sampling_enabled,
                "gmt_sampling": {name: value for name, value in vars(self.cfg).items()
                                 if name.startswith(("adaptive_", "tracking_", "difficulty_", "sampling_uniform_",
                                                     "motion_sampling_")) or name == "motion_metrics_alpha"},
            }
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
        if self._native_enabled:
            compatible = state == self.pool_checkpoint_state()
            if not compatible:
                print("[MotionPool] Resume with new data/config: retaining model, optimizer and normalization; "
                      "rebuilding pools and sampling statistics", flush=True)
            return compatible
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
    pool_interval_iterations: int = 250
    pool_sampling_strategy: str = "s0_native"
    sampling_config: str | None = None
    native_sync_interval_iterations: int = 200
    native_bin_frames: int = 50
    native_uniform_ratio: float = 0.1
    native_failure_cap: float = 200.0
    adaptive_random_start_within_bin: bool = True
    pool_replacement_fraction: float = 0.25
    pool_resume_replan: bool = False
    fixed_eval_assignments: bool = False
    pool_seed: int = 42  # Must be identical on all ranks; separate from env seed.
    load_stagger_seconds: float = 0.0
