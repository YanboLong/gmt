"""Source -> directory -> whole-motion category sampling weights.

This module changes clip selection only.  Category membership is the fraction
of a clip's frames in that category; it never restricts the sampled start frame.
The caller supplies its S0/GMT scores, including any pool-slot multiplicity.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import torch
import yaml


CATEGORIES = ("floor", "kneel", "squat", "jump", "run", "walk", "in_place", "standing", "unknown")
OTHER = "__other__"


def _positive_weights(value, label):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{label} must be a nonempty weight mapping")
    result = {}
    for name, weight in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} names must be nonempty strings")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"{label}/{name}: weight must be finite and positive")
        result[name] = float(weight)
    return result


def _relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) in {"", "."}:
        raise ValueError(f"Expected a nonempty relative path: {value!r}")
    return path.as_posix()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class SamplingWeights:
    """Apply conditional group shares to nonnegative clip scores.

    ``dataset_weights`` supplies all catalogue dataset shares independently of
    the metadata index. Omission preserves legacy catalogue weights (or frame
    totals). Explicit mappings must cover every dataset, so adding data cannot
    silently change the requested experiment distribution.

    ``directory_weights`` maps catalogue dataset names to relative directory
    weight maps.  The longest matching path wins; ``__other__`` contains the
    remainder and defaults to weight 1.  ``category_weights`` is one optional
    class weight map applied within each directory, also with an implicit
    ``__other__: 1``.  Omitted layers are bypassed, not made uniform.

    A branch absent from the current pool is removed from that draw's available
    branches.  Its siblings are renormalized and diagnostics report the absence.
    Neither fixed loading quotas nor a guarantee of executed category durations
    are implied.
    """

    def __init__(self, catalogue, config_path=None, device="cpu"):
        self.device = torch.device(device)
        self.catalogue = catalogue
        self.motion_count = len(catalogue["motions"])
        self.source_names = [item["name"] for item in catalogue["datasets"]]
        if not self.motion_count or len(set(self.source_names)) != len(self.source_names):
            raise ValueError("Sampling weights need nonempty motions and unique dataset names")
        config = {}
        self.config_path = None if not config_path else Path(config_path).resolve()
        if self.config_path and self.config_path.is_dir():
            self.config_path = self.config_path / "config.yaml"
        if self.config_path:
            config = yaml.safe_load(self.config_path.read_text()) or {}
        if isinstance(config, dict) and ("index" in config or "data" in config):
            from .motion_config import read_data_config, SAMPLING_KEYS

            indexed = read_data_config(self.config_path)
            expected = [{"name": entry["path"], "weight": entry["weight"]} for entry in indexed["datasets"]]
            if catalogue["datasets"] != expected:
                raise ValueError("Data YAML changed or its selected datasets do not match the loaded catalogue")
            config = {key: indexed[key] for key in SAMPLING_KEYS if key in indexed}
        if not isinstance(config, dict) or set(config) - {
            "dataset_weights", "directory_weights", "category_weights", "category_manifest"
        }:
            raise ValueError("Sampling config accepts dataset_weights, directory_weights, "
                             "category_weights and category_manifest")
        dataset_cfg = config.get("dataset_weights")
        if dataset_cfg is not None:
            dataset_cfg = _positive_weights(dataset_cfg, "dataset_weights")
            missing = set(self.source_names) - set(dataset_cfg)
            unknown = set(dataset_cfg) - set(self.source_names)
            if missing or unknown:
                raise ValueError("dataset_weights must cover exactly the catalogue datasets; "
                                 f"missing={sorted(missing)}, unknown={sorted(unknown)}")
        directory_cfg = config.get("directory_weights") or {}
        if not isinstance(directory_cfg, dict) or set(directory_cfg) - set(self.source_names):
            raise ValueError("directory_weights must name existing catalogue datasets")
        category_cfg = config.get("category_weights")
        self.category_names = []
        if category_cfg is not None:
            category_cfg = _positive_weights(category_cfg, "category_weights")
            if set(category_cfg) - set(CATEGORIES) - {OTHER}:
                raise ValueError(f"Unknown motion categories: {sorted(set(category_cfg) - set(CATEGORIES) - {OTHER})}")
            category_cfg.setdefault(OTHER, 1.0)
            self.category_names = list(category_cfg)

        motions = catalogue["motions"]
        source_ids = [int(motion["dataset"]) for motion in motions]
        if min(source_ids) < 0 or max(source_ids) >= len(self.source_names):
            raise ValueError("Invalid catalogue dataset index")
        self.source_ids = torch.tensor(source_ids, device=self.device, dtype=torch.long)
        frame_totals = [0] * len(self.source_names)
        for motion in motions:
            frame_totals[motion["dataset"]] += motion["frames"]
        source_weights = ([dataset_cfg[name] for name in self.source_names] if dataset_cfg is not None else
                          [item["weight"] if item["weight"] is not None else float(frame_totals[i])
                           for i, item in enumerate(catalogue["datasets"])])
        if any(not math.isfinite(w) or w <= 0 for w in source_weights):
            raise ValueError("Catalogue source weights must be finite and positive")
        # Also feed these priors into GMT's pre-normalization difficulty mixture.
        # Overriding only the final group masses would leave the old index's
        # weights affecting its adaptive/uniform mixture inside each group.
        self.dataset_prior_weights = tuple(source_weights)
        self.source_weights = torch.tensor(source_weights, device=self.device, dtype=torch.float64)
        self.source_weights /= self.source_weights.sum()

        self.bucket_names = []
        bucket_sources, bucket_weights = [], []
        bucket_ids = [-1] * self.motion_count
        normalized_directories = {}
        members = [[] for _ in self.source_names]
        for i, source in enumerate(source_ids):
            members[source].append(i)
        for source, name in enumerate(self.source_names):
            weights = directory_cfg.get(name)
            if weights is None or weights == {}:
                bucket = len(self.bucket_names)
                self.bucket_names.append(f"{name}/__all__")
                bucket_sources.append(source)
                bucket_weights.append(1.0)
                for i in members[source]:
                    bucket_ids[i] = bucket
                continue
            weights = _positive_weights(weights, f"directory_weights/{name}")
            normalized = {(_relative_path(key) if key != OTHER else key): value for key, value in weights.items()}
            if len(normalized) != len(weights):
                raise ValueError(f"Duplicate normalized directories in {name}")
            normalized.setdefault(OTHER, 1.0)
            normalized_directories[name] = normalized
            ids = {}
            for directory, weight in normalized.items():
                ids[directory] = len(self.bucket_names)
                self.bucket_names.append(f"{name}/{directory}")
                bucket_sources.append(source)
                bucket_weights.append(weight)
            ordered = sorted((key for key in ids if key != OTHER), key=lambda key: (-len(PurePosixPath(key).parts), key))
            matched = set()
            for i in members[source]:
                path = _relative_path(motions[i]["path"])
                relative = path[len(name) + 1:] if path.startswith(name + "/") else path
                matches = [key for key in ordered if relative.startswith(key + "/")]
                matched.update(matches)
                bucket_ids[i] = ids[matches[0] if matches else OTHER]
            if set(ordered) - matched:
                raise ValueError(f"Directory rules match no motions in {name}: {sorted(set(ordered) - matched)}")
        self.bucket_ids = torch.tensor(bucket_ids, device=self.device, dtype=torch.long)
        self.bucket_sources = torch.tensor(bucket_sources, device=self.device, dtype=torch.long)
        self.bucket_weights = torch.tensor(bucket_weights, device=self.device, dtype=torch.float64)
        self.category_fractions = None
        self.category_weights = None
        manifest_digest = None
        if category_cfg is not None:
            manifest = config.get("category_manifest")
            if not isinstance(manifest, str) or not manifest:
                raise ValueError("category_weights requires category_manifest")
            manifest_path = Path(manifest)
            if not manifest_path.is_absolute():
                manifest_path = self.config_path.parent / manifest_path
            rows, manifest_digest = self._load_categories(manifest_path)
            named = [key for key in category_cfg if key != OTHER]
            values = []
            for motion in motions:
                counts = rows[motion["path"]]
                n = motion["frames"]
                values.append([((n - sum(counts[key] for key in named)) if key == OTHER else counts[key]) / n
                               for key in self.category_names])
            self.category_fractions = torch.tensor(values, device=self.device, dtype=torch.float64)
            self.category_weights = torch.tensor(list(category_cfg.values()), device=self.device, dtype=torch.float64)
        self.config_digest = _digest({"scheme": "source-directory-clip-category-v1",
                                     "source_names": self.source_names, "source_weights": source_weights,
                                     "directory_weights": normalized_directories,
                                     "category_weights": category_cfg, "category_manifest_sha256": manifest_digest})
        self._full_indices = torch.arange(self.motion_count, device=self.device)

    def _load_categories(self, path):
        expected = {motion["path"]: motion for motion in self.catalogue["motions"]}
        rows = {}
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for line_number, raw in enumerate(stream, 1):
                digest.update(raw)
                if not raw.strip():
                    continue
                row = json.loads(raw)
                name = row.get("path")
                if name not in expected:
                    continue
                if name in rows:
                    raise ValueError(f"Duplicate classified motion {name} at {path}:{line_number}")
                motion = expected[name]
                if row.get("status", "ok") != "ok":
                    raise ValueError(f"Classification failed for {name}")
                if (row.get("frames") != motion["frames"]
                        or not math.isclose(float(row.get("fps", 0)), motion["fps"], abs_tol=1e-6)
                        or row.get("size_bytes") != motion["size_bytes"]):
                    raise ValueError(f"Classification metadata is stale for {name}; rebuild the classification manifest")
                counts = row.get("frames_by_class")
                if (not isinstance(counts, dict) or set(counts) != set(CATEGORIES)
                        or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts.values())
                        or sum(counts.values()) != motion["frames"]):
                    raise ValueError(f"Invalid frames_by_class for {name}")
                rows[name] = counts
        missing = expected.keys() - rows.keys()
        if missing:
            raise ValueError(f"Classification manifest misses {len(missing)} motions, e.g. {next(iter(missing))}")
        return rows, digest.hexdigest()

    def _inputs(self, scores, global_indices):
        scores = torch.as_tensor(scores, device=self.device)
        if not scores.is_floating_point():
            scores = scores.float()
        ids = self._full_indices if global_indices is None else torch.as_tensor(global_indices, device=self.device, dtype=torch.long)
        if scores.ndim != 1 or ids.ndim != 1 or scores.numel() != ids.numel() or not scores.numel():
            raise ValueError("Scores and global_indices must be nonempty vectors of equal length")
        if global_indices is None and scores.numel() != self.motion_count:
            raise ValueError("Full-catalogue scores require one value per motion")
        valid = torch.isfinite(scores).all() & (scores >= 0).all() & (ids >= 0).all() & (ids < self.motion_count).all()
        if scores.device.type == "cpu":
            if not bool(valid):
                raise ValueError("Scores must be finite/nonnegative and global_indices in range")
        else:
            torch._assert_async(valid, "Invalid motion sampling scores or indices")
        return scores, ids

    def _calculate(self, scores, ids):
        buckets = self.bucket_ids[ids]
        count = self.bucket_weights.numel()
        dtype = scores.dtype
        # Zero-score branches remain trainable: fall back to uniform clip mass
        # inside that branch instead of silently deleting configured data.
        bucket_sums = torch.zeros(count, device=self.device, dtype=dtype).scatter_add_(0, buckets, scores)
        effective = torch.where(bucket_sums[buckets] > 0, scores, torch.ones_like(scores))
        category_present = None
        if self.category_fractions is None:
            sums = torch.zeros_like(bucket_sums).scatter_add_(0, buckets, effective)
            within = effective / sums[buckets].clamp_min(torch.finfo(dtype).tiny)
        else:
            fractions = self.category_fractions[ids].to(dtype=dtype)
            raw = effective[:, None] * fractions
            sums = torch.zeros((count, len(self.category_names)), device=self.device, dtype=dtype)
            sums.index_add_(0, buckets, raw)
            # A category with members but zero supplied scores uses membership
            # fractions as its fallback, retaining the requested class share.
            totals = torch.zeros_like(sums).index_add_(0, buckets, fractions)
            raw = torch.where((sums[buckets] > 0), raw, fractions)
            sums = torch.where(sums > 0, sums, totals)
            category_present = sums > 0
            targets = self.category_weights.to(dtype)[None, :] * category_present
            targets /= targets.sum(dim=1, keepdim=True).clamp_min(torch.finfo(dtype).tiny)
            within = (raw / sums[buckets].clamp_min(torch.finfo(dtype).tiny) * targets[buckets]).sum(dim=1)
        residents = torch.zeros(count, device=self.device, dtype=dtype).scatter_add_(0, buckets, torch.ones_like(scores))
        directory_mass = self.bucket_weights.to(dtype) * (residents > 0)
        source_sums = torch.zeros(len(self.source_names), device=self.device, dtype=dtype)
        source_sums.scatter_add_(0, self.bucket_sources, directory_mass)
        source_mass = self.source_weights.to(dtype) * (source_sums > 0)
        source_mass /= source_mass.sum().clamp_min(torch.finfo(dtype).tiny)
        targets = directory_mass / source_sums[self.bucket_sources].clamp_min(torch.finfo(dtype).tiny)
        targets *= source_mass[self.bucket_sources]
        probability = within * targets[buckets]
        probability /= probability.sum().clamp_min(torch.finfo(dtype).tiny)
        return probability, source_mass, targets, residents, category_present

    def apply(self, scores, global_indices=None):
        """Return probabilities in the supplied score/ID order (duplicates allowed)."""
        values, ids = self._inputs(scores, global_indices)
        return self._calculate(values, ids)[0]

    def diagnostics(self, scores, global_indices=None):
        """CPU-readable shares and absent branches; call for logging, not each step."""
        values, ids = self._inputs(scores, global_indices)
        probability, source_mass, bucket_mass, residents, categories = self._calculate(values, ids)
        expected = self.source_weights.cpu().tolist()
        actual = source_mass.detach().cpu().tolist()
        bucket_mass = bucket_mass.detach().cpu().tolist()
        residents = residents.cpu().tolist()
        result = {"config_digest": self.config_digest,
                  "sources": {name: {"target": expected[i], "available_target": actual[i]}
                              for i, name in enumerate(self.source_names)},
                  "directories": {name: {"probability": bucket_mass[i], "resident_slots": int(residents[i])}
                                  for i, name in enumerate(self.bucket_names)},
                  "missing_sources": [name for i, name in enumerate(self.source_names) if actual[i] == 0],
                  "missing_directories": [name for i, name in enumerate(self.bucket_names) if residents[i] == 0],
                  "category_semantics": "whole_clip_mixture_not_start_frame_or_executed_duration",
                  "probability_sum": float(probability.sum().item())}
        if categories is not None:
            available = categories.cpu().tolist()
            weights = self.category_weights.cpu().tolist()
            result["categories"] = {}
            for i, bucket in enumerate(self.bucket_names):
                total = sum(w for w, present in zip(weights, available[i]) if present)
                result["categories"][bucket] = {
                    "conditional_targets": {name: (weights[j] / total if total and available[i][j] else 0.0)
                                            for j, name in enumerate(self.category_names)},
                    "missing": [name for j, name in enumerate(self.category_names) if not available[i][j]]}
        return result
