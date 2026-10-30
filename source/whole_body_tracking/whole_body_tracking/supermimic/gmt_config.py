"""Separate GMT-compatible SuperMimic protocols; original tasks stay unchanged."""

from dataclasses import dataclass

from .config import SuperMimicCfg
from .depth_config import DepthSuperMimicCfg


def _validate_protocol(cfg):
    if cfg.latent_dim != 40 or cfg.fsq_tokens != 2 or cfg.fsq_levels != 9:
        raise ValueError("The GMT SuperMimic protocol requires 2 x 20 FSQ dimensions with 9 levels")
    if cfg.history_length != 10 or cfg.future_frames != 10:
        raise ValueError("The GMT SuperMimic protocol requires 10 proprio frames and 10 command frames")
    if cfg.policy_protocol != "supermimic_gmt_v1":
        raise ValueError("Unsupported GMT SuperMimic policy protocol")


@dataclass
class GmtSuperMimicCfg(SuperMimicCfg):
    experiment_name: str = "a3u_flat_supermimic_gmt"
    policy_protocol: str = "supermimic_gmt_v1"
    latent_dim: int = 40
    fsq_tokens: int = 2
    fsq_levels: int = 9

    def validate(self):
        super().validate()
        _validate_protocol(self)


@dataclass
class GmtFallRecoverySuperMimicCfg(GmtSuperMimicCfg):
    experiment_name: str = "a3u_flat_supermimic_gmt_fall_recovery"


@dataclass
class GmtDepthSuperMimicCfg(DepthSuperMimicCfg):
    experiment_name: str = "a3u_depth_supermimic_gmt"
    policy_protocol: str = "supermimic_gmt_v1"
    latent_dim: int = 40
    fsq_tokens: int = 2
    fsq_levels: int = 9

    def validate(self):
        super().validate()
        _validate_protocol(self)
        if self.flat_checkpoint:
            raise ValueError("GMT depth training starts jointly; initialize via its own resume checkpoint only")
