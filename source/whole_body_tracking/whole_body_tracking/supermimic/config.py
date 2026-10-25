"""Single-GPU defaults from SuperMimic, arXiv:2610.28480, Tables A.4/A.5."""

import math
from dataclasses import asdict, dataclass, fields


@dataclass
class SuperMimicCfg:
    experiment_name: str = "a3u_flat_supermimic"
    run_name: str = ""
    logger: str = "tensorboard"
    wandb_project: str = "gmt"
    neptune_project: str = "gmt"
    device: str = "cuda:0"
    resume: bool = False
    load_run: str = ".*"
    load_checkpoint: str = "model_[0-9]+.pt"
    log_interval: int = 1
    motion_stats_interval: int = 200  # Vector environment steps, as in GMT; 0 disables the table.
    episode_buffer_size: int = 100
    algorithm_revision: int = 4
    explicit_integration: bool = False
    # Fixed nominal scales for online prediction diagnostics, in delta layout order.
    # These GMT values are explicit: the paper does not publish its nominal constants.
    # Optimizer loss still uses output std with TrackingMath.error_floor (revision 4).
    world_error_scales: tuple[float, ...] = (0.05, 0.1, 0.5, 1.0, 0.1, 2.0)
    world_diagnostic_interval: int = 50  # Iterations; 0 disables the additional online forward passes.
    world_diagnostic_envs: int = 256
    world_hidden: tuple[int, ...] = (2048, 2048, 2048)
    encoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    decoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden: tuple[int, ...] = (256, 128)
    latent_dim: int = 32
    history_length: int = 10
    future_frames: int = 10
    world_window: int = 8
    horizon: int = 32
    world_batches: int = 10
    world_batch_size: int = 2048
    imagination_batch_size: int = 4096
    critic_epochs: int = 5
    critic_minibatches: int = 4
    replay_steps: int = 1000
    replay_device: str = "gpu"  # Use the simulation device; "cuda" is a legacy alias, "cpu" opts out.
    warmup_steps: int = 64
    world_only_iterations: int = 500
    compile_kernels: bool = True
    compile_backend: str = "inductor"
    amp_dtype: str = "bf16"  # CUDA MLPs use bf16; geometry and CPU execution remain fp32.
    learning_rate: float = 2e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: float = 1.0
    actor_grad_value: float = 0.1
    action_noise: float = 0.1
    update_to_data: float = 0.4
    # vibed counts optimizer rounds too: each round collects 1 / UTD vector steps.
    lr_decay_iterations: int = 250000
    lr_final_fraction: float = 0.03
    max_iterations: int = 320000
    save_interval: int = 1000
    seed: int = 42

    def to_dict(self):
        return asdict(self)

    def from_dict(self, values):
        names = {field.name for field in fields(self)}
        if values.keys() - names:
            raise ValueError(f"Unknown SuperMimic configuration keys: {values.keys() - names}")
        for key, value in values.items():
            setattr(self, key, tuple(value) if isinstance(getattr(self, key), tuple) else value)
        return self

    def validate(self):
        # Isaac Lab's CLI parser maps unquoted ``agent.amp_dtype=none`` to None.
        # Keep checkpoints and model configuration in the canonical string form.
        if self.amp_dtype is None:
            self.amp_dtype = "none"
        unexpected = vars(self).keys() - {field.name for field in fields(self)}
        if unexpected:
            raise ValueError(f"Unknown SuperMimic configuration keys: {unexpected}")
        for name in (
            "history_length",
            "future_frames",
            "world_window",
            "horizon",
            "world_batches",
            "world_batch_size",
            "imagination_batch_size",
            "critic_epochs",
            "critic_minibatches",
            "replay_steps",
            "max_iterations",
            "save_interval",
            "lr_decay_iterations",
            "warmup_steps",
            "log_interval",
            "episode_buffer_size",
            "world_diagnostic_envs",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("world_hidden", "encoder_hidden", "decoder_hidden", "critic_hidden"):
            if not getattr(self, name) or any(width <= 0 for width in getattr(self, name)):
                raise ValueError(f"{name} must contain positive hidden widths")
        if self.latent_dim <= 0 or self.learning_rate <= 0 or self.max_grad_norm <= 0 or self.actor_grad_value <= 0:
            raise ValueError("Invalid latent dimension, learning rate or gradient clipping")
        if self.action_noise < 0 or not 0 < self.lr_final_fraction <= 1:
            raise ValueError("Invalid exploration noise or final learning rate fraction")
        if self.replay_steps < max(self.world_window, self.history_length):
            raise ValueError("replay_steps must cover both world_window and history_length")
        if not 0 < self.update_to_data <= 1:
            raise ValueError("update_to_data must be in (0, 1]")
        if not 0 < self.gamma < 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("invalid discount or lambda")
        if self.imagination_batch_size * self.horizon < self.critic_minibatches:
            raise ValueError("critic minibatches exceed imagined samples")
        if self.world_only_iterations < 0:
            raise ValueError("world_only_iterations must be nonnegative")
        if self.motion_stats_interval < 0:
            raise ValueError("motion_stats_interval must be nonnegative")
        if self.world_diagnostic_interval < 0:
            raise ValueError("world_diagnostic_interval must be nonnegative")
        if self.replay_device not in {"cpu", "gpu", "cuda"} or self.amp_dtype not in {"none", "bf16"}:
            raise ValueError("Invalid replay device or AMP dtype")
        if self.compile_backend not in {"inductor", "aot_eager", "eager"}:
            raise ValueError("Unsupported compile backend")
        if len(self.world_error_scales) != 6 or any(
            not math.isfinite(value) or value <= 0 for value in self.world_error_scales
        ):
            raise ValueError("world_error_scales must contain six positive finite physical scales")
        if self.logger not in {"tensorboard", "wandb", "neptune"}:
            raise ValueError("Unsupported logger")

    def lr_factor(self, iteration: int) -> float:
        progress = min(max(iteration / self.lr_decay_iterations, 0.0), 1.0)
        return self.lr_final_fraction + (1 - self.lr_final_fraction) * (1 + math.cos(math.pi * progress)) / 2

    def collection_steps(self, iteration: int) -> int:
        """0.4 updates/vector-step gives alternating 2/3 steps, without rounding drift."""
        return math.floor((iteration + 1) / self.update_to_data) - math.floor(iteration / self.update_to_data)
