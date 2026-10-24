"""Registration for the standalone A3U model-based motion tracker."""

import gymnasium as gym

gym.register(
    id="Tracking-Flat-A3U-SuperMimic-v0",
    entry_point=f"{__name__}.env:SuperMimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A3USuperMimicEnvCfg",
        "supermimic_cfg_entry_point": "whole_body_tracking.supermimic.config:SuperMimicCfg",
    },
)
