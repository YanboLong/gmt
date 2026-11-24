import gymnasium as gym
from . import agents

# v0：原有全量加载路径；每个 rank 将选中的全部 NPZ 动作常驻显存，不轮换。
# v1：保持 v0 的 A3U 机器人、物理、观测、奖励和 Sonic PPO 网络/超参数；
#     S0 原生全库失败率抽池：默认每 250 次 PPO 更新各 rank 独立有放回重抽整个池，
#     50 帧全库 bin 的访问/失败统计每 200 轮跨卡平均；均保留 10% 均匀分量。
#     每卡最多 1024 抽样槽位、400 万帧；重复动作去重加载、概率保留重复次数。
#     池内仍用 GMT 跟踪误差+存活率，叠加版本/子目录/整动作类别条件权重和 bin 内随机起点。
#     换池全环境 reset；全库及 GMT clip/bin 统计不因离池丢失，随 checkpoint 保存。
#     critic 归一化在 rollout 内固定、PPO 后跨 rank 合并；随机池不按虚构覆盖周期冻结。
#     回合指标按真实完成回合跨 rank 加权，强制换池 reset 单独计数；支持固定动作集评估。
#     未启用 S0 v2_hybrid 困难动作重放或 PKL/FK 加载。
#     仍读取 GMT 预计算 NPZ，严格校验 FPS == 控制频率；支持 JSON 索引避免 CPFS 扫描。
#     DLC 多节点通过 scripts/train_dlc.py 启动 torchrun；各 rank 使用不同环境种子，
#     pool_seed 在全局保持一致，主日志/模型仅 rank 0 写入，池清单按 rank 分开记录。
#     v1 日志独立保存到 a3u_flat_sonic_v1；续训可换数据/分组，不兼容时只重建采样状态。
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

gym.register(
    id="Tracking-Flat-A3U-Sonic-v1",
    entry_point="whole_body_tracking.tasks.tracking.a3u_env:A3UTrackingEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:A3UFlatSonicV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A3USonicV1PPORunnerCfg",
    },
)
