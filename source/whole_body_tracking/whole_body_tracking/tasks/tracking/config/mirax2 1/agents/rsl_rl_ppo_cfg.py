from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from whole_body_tracking.rsl_rl.rl_cfg import (
    RslRlPpoAlgorithmCfg as WbtRslRlPpoAlgorithmCfg,
    RslRlPpoSonicRobotMotionActorCriticCfg,
    RslRlPpoTransformerActorCriticCfg,
)

# SONIC 论文 Table 4 训练超参（与 Isaac Lab 中 PPO 字段对应）
_SONIC_TABLE4_ALGORITHM = dict(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.004,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=2.0e-5,
    critic_learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=0.1,
    adaptive_lr_min=1.0e-5,
    adaptive_lr_max=2.0e-4,
    actor_std_clamp_min=0.001,
    actor_std_clamp_max=0.5,
)


@configclass
class MIRAX2_1_FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 60000
    save_interval = 500
    experiment_name = "MIRAX2.1_flat"
    empirical_normalization = False
    clip_actions = 20.0
    policy = RslRlPpoTransformerActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        # Transformer 参数
        proprio_dim=93,             # 本体感受单帧维度：ang_vel(3)+joint_pos(N)+joint_vel(N)+action(N)
        history_length=10,          # 历史帧数
        cmd_per_frame_dim=64,       # 命令每帧维度：anchor_ori_b(6)+joint_pos(N)+joint_vel(N)
        cmd_window_len=5,          # 命令窗口 = 5(past) + 1(current) + 10(future)
        emb_dim=128,
        nhead=4,
        num_layers=3,
        dropout=0.0,
        use_moe=True,
        num_experts=4,
        # ---- 残差微调（默认关闭）----
        # use_actor_residual=True 时必填：与 runner.save 相同格式的 .pt（含 model_state_dict）
        use_actor_residual=False,
        pretrained_checkpoint_path="/home/midea/locomotion/gmt/logs/rsl_rl/MIRAX2.1_flat/2026-03-28_14-25-03_gmt/model_30000.pt",
        residual_mlp_hidden_dims=[512, 256, 256],  # 与 rl_cfg 默认一致，可改
        pretrained_load_strict=False,  # 旧 ckpt 无 residual_mlp 权重时需 False
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="fixed", # "adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.015,
        max_grad_norm=1.0,
    )

@configclass
class MIRAX2_1_FlatSonicPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Table 4 超参 + SONIC 单路 robot motion + FSQ + L_recon。"""

    num_steps_per_env = 24
    max_iterations = 60000
    save_interval = 500
    experiment_name = "MIRAX2.1_flat_sonic"
    empirical_normalization = False
    clip_actions = 20.0
    policy = RslRlPpoSonicRobotMotionActorCriticCfg(
        init_noise_std=0.5,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[1024, 512, 256, 128],
        activation="elu",
        proprio_dim=93,
        history_length=10,
        cmd_per_frame_dim=64,
        cmd_window_len=10,
        token_dim=64,
        fsq_num_levels=32,
        enable_motion_reconstruction=True,
    )
    algorithm = WbtRslRlPpoAlgorithmCfg(
        motion_reconstruction_coef=1.0,
        **_SONIC_TABLE4_ALGORITHM,
    )


LOW_FREQ_SCALE = 0.5


@configclass
class MIRAX2_1_FlatLowFreqPPORunnerCfg(MIRAX2_1_FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = round(self.num_steps_per_env * LOW_FREQ_SCALE)
        self.algorithm.gamma = self.algorithm.gamma ** (1 / LOW_FREQ_SCALE)
        self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)

@configclass
class MIRAX2_1_FlatSonicLowFreqPPORunnerCfg(MIRAX2_1_FlatSonicPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = round(self.num_steps_per_env * LOW_FREQ_SCALE)
        self.algorithm.gamma = self.algorithm.gamma ** (1 / LOW_FREQ_SCALE)
        self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)