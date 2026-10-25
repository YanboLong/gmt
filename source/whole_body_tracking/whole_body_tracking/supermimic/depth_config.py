"""One-loop A3U terrain tracking with camera-derived actor observations."""

from dataclasses import dataclass

from .config import SuperMimicCfg


@dataclass
class DepthSuperMimicCfg(SuperMimicCfg):
    experiment_name: str = "a3u_depth_supermimic"
    world_only_iterations: int = 0
    replay_steps: int = 256
    world_batch_size: int = 256
    imagination_batch_size: int = 256
    terrain_latent_dim: int = 32
    terrain_hidden: tuple[int, ...] = (128, 64)
    perception_width: int = 16
    perception_max_residual: float = 0.05
    perception_batch_size: int = 128
    perception_updates: int = 1
    reference_padding: int = 4
    # Optional initialization, distinct from resuming a complete depth run.
    flat_checkpoint: str = ""

    def validate(self):
        super().validate()
        if self.world_only_iterations != 0:
            raise ValueError("The depth task updates dynamics and policy together; world_only_iterations must be 0")
        for name in ("terrain_latent_dim", "perception_width", "perception_batch_size", "perception_updates"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not self.terrain_hidden or min(self.terrain_hidden) <= 0:
            raise ValueError("terrain_hidden must contain positive widths")
        if not 0 < self.perception_max_residual <= 0.2:
            raise ValueError("perception_max_residual must be in (0, 0.2] metres")
        if self.reference_padding < 4:
            raise ValueError("reference_padding must cover smoothing and central velocity differences")
