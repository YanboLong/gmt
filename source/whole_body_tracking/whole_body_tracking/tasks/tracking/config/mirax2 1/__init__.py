import gymnasium as gym

from . import agents, flat_env_cfg

##
# Register Gym environments.
##

gym.register(
    id="Tracking-Flat-MIRAX2.1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.MIRAX2_1_FlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MIRAX2_1_FlatPPORunnerCfg",
    },
)

gym.register(
    id="Tracking-Flat-MIRAX2.1-Wo-State-Estimation-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.MIRAX2_1_FlatWoStateEstimationEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MIRAX2_1_FlatPPORunnerCfg",
    },
)



gym.register(
    id="Tracking-Flat-MIRAX2.1-Sonic-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.MIRAX2_1_FlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MIRAX2_1_FlatSonicPPORunnerCfg",
    },
)


gym.register(
    id="Tracking-Flat-MIRAX2.1-Sonic-AMP-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.MIRAX2_1_FlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MIRAX2_1_FlatSonicAMPPPORunnerCfg",
    },
)


gym.register(
    id="Tracking-Flat-MIRAX2.1-Sonic-MultiCritic-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.MIRAX2_1_FlatEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MIRAX2_1_FlatSonicMultiCriticPPORunnerCfg",
    },
)


gym.register(
    id="MIRAX2.1-Dancing",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.MIRAX2_1_FlatDancingEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MIRAX2_1_FlatDancingPPORunnerCfg",
    },
)


gym.register(
    id="MIRAX2.1-Dancing-MultiCritic",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": flat_env_cfg.MIRAX2_1_FlatDancingEnvCfg,
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MIRAX2_1_FlatDancingMultiCriticPPORunnerCfg",
    },
)