import gymnasium as gym
from . import agents

gym.register(
    id="Tracking-Flat-A3U-Sonic-v0",
    entry_point="whole_body_tracking.tasks.tracking.a3u_env:A3UTrackingEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:A3UFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A3USonicPPORunnerCfg",
    },
)
