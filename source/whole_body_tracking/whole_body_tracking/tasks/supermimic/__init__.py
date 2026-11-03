"""Registration for the standalone A3U model-based motion tracker."""

import gymnasium as gym

gym.register(
    id="Tracking-Flat-A3U-SuperMimic-v0",
    entry_point=f"{__name__}.env:SuperMimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A3USuperMimicEnvCfg",
        "supermimic_cfg_entry_point": "whole_body_tracking.supermimic.learning.config:SuperMimicCfg",
    },
)

gym.register(
    id="Tracking-Terrain-A3U-SuperMimic-v0",
    entry_point=f"{__name__}.depth_env:DepthEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.terrain_env_cfg:A3USuperMimicTerrainEnvCfg",
        "supermimic_cfg_entry_point": "whole_body_tracking.supermimic.learning.config:DepthSuperMimicCfg",
    },
)

gym.register(
    id="Tracking-Flat-A3U-SuperMimic-gmt-v0",
    entry_point=f"{__name__}.gmt_env:GmtSuperMimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gmt_env_cfg:A3UGmtSuperMimicEnvCfg",
        "supermimic_cfg_entry_point": "whole_body_tracking.supermimic.learning.config:GmtSuperMimicCfg",
    },
)

gym.register(
    id="Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0",
    entry_point=f"{__name__}.gmt_env:GmtSuperMimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gmt_env_cfg:A3UGmtSuperMimicFallRecoveryEnvCfg",
        "supermimic_cfg_entry_point": "whole_body_tracking.supermimic.learning.config:GmtFallRecoverySuperMimicCfg",
    },
)

gym.register(
    id="Tracking-Terrain-A3U-SuperMimic-gmt-v0",
    entry_point=f"{__name__}.gmt_env:GmtDepthEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gmt_env_cfg:A3UGmtSuperMimicTerrainEnvCfg",
        "supermimic_cfg_entry_point": "whole_body_tracking.supermimic.learning.config:GmtDepthSuperMimicCfg",
    },
)
