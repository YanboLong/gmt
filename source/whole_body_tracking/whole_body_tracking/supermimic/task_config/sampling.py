"""Simulator-independent task parameters for GMT's hierarchical motion sampler."""

from dataclasses import asdict, dataclass, fields
import math


@dataclass
class HierarchicalSamplingCfg:
    # GMT-Sonic's duration prior and bounded physical-error curriculum. These
    # are sampling parameters, independent of reward weights and policy losses.
    bin_duration_s: float = 2.0
    warmup_s: float = 150.0
    ramp_s: float = 1000.0
    difficulty_power: float = 2.0
    difficulty_fail_weight: float = 0.1
    difficulty_min_mult: float = 0.25
    difficulty_max_mult: float = 4.0
    uniform_floor: float = 0.02
    tracking_anchor_z_weight: float = 1.0
    tracking_error_clip: float = 1.0
    tracking_min_steps: float = 2000.0
    tracking_bin_min_steps: float = 400.0
    metrics_alpha: float = 0.05
    count_decay: float = 0.001
    bin_min_count: float = 20.0
    hard_fail_min_count: float = 20.0
    hard_fail_threshold: float = 0.98
    hard_fail_attenuation: float = 0.2
    bin_min_mult: float = 0.33
    bin_hard_min_mult: float = 0.02
    bin_max_mult: float = 3.0
    bin_uniform_ratio: float = 0.02
    kernel_size: int = 3
    kernel_decay: float = 0.4

    def validate(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"sampling.{item.name} must be a finite number")
            if value < 0:
                raise ValueError(f"sampling.{item.name} must be nonnegative")
        for name in ("bin_duration_s", "difficulty_power", "tracking_error_clip", "tracking_min_steps",
                     "tracking_bin_min_steps", "bin_min_count", "hard_fail_min_count"):
            if getattr(self, name) <= 0:
                raise ValueError(f"sampling.{name} must be positive")
        for name in ("uniform_floor", "metrics_alpha", "count_decay", "hard_fail_threshold",
                     "hard_fail_attenuation", "kernel_decay"):
            if getattr(self, name) > 1:
                raise ValueError(f"sampling.{name} must be in [0, 1]")
        if self.metrics_alpha == 0 or self.hard_fail_attenuation == 0:
            raise ValueError("sampling EMA and hard-failure attenuation must be positive")
        if not 0 < self.difficulty_min_mult <= 1 <= self.difficulty_max_mult:
            raise ValueError("sampling difficulty multipliers must contain 1 and have a positive lower bound")
        if not 0 <= self.bin_hard_min_mult <= self.bin_min_mult <= 1 <= self.bin_max_mult:
            raise ValueError("sampling bin bounds must satisfy 0 <= hard_min <= min <= 1 <= max")
        if self.kernel_size < 1 or not isinstance(self.kernel_size, int):
            raise ValueError("sampling.kernel_size must be a positive integer")
        return self

    def to_dict(self):
        return asdict(self)
