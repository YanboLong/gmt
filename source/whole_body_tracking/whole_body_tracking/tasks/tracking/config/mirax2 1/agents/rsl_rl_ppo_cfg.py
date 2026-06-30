from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from whole_body_tracking.rsl_rl.rl_cfg import (
    RslRlAmpCfg,
    RslRlMultiCriticPpoAlgorithmCfg,
    RslRlPpoAlgorithmCfg as WbtRslRlPpoAlgorithmCfg,
    RslRlPpoMultiCriticActorCriticCfg,
    RslRlPpoSonicRobotMotionActorCriticCfg,
    RslRlPpoTransformerActorCriticCfg,
)
from whole_body_tracking.tasks.tracking.mdp.reward_grouping import get_tracking_group_weights, get_tracking_reward_groups

# SONIC 论文 Table 4 训练超参（与 Isaac Lab 中 PPO 字段对应）
_SONIC_TABLE4_ALGORITHM = dict(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.003,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=2.0e-5,
    critic_learning_rate=3.0e-4,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.015,
    max_grad_norm=0.1,
    max_grad_norm_critic=0.5,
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
    empirical_normalization = True
    clip_actions = 20.0
    policy = RslRlPpoSonicRobotMotionActorCriticCfg(
        init_noise_std=0.05,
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

        # 第二阶段：可选从 stage-1 .pt 加载 E_r（仅新训练生效，--resume 时忽略）
        command_encoder_checkpoint_path="/home/midea/locomotion/gmt/logs/rsl_rl/MIRAX2.1_flat_sonic_multi_critic/2026-06-22_18-18-23_gmt/model_65500.pt",
        # 是否冻结 encoder 与是否加载外部权重解耦
        freeze_command_encoder=True,

        history_encoder_type="cnn",
        history_emb_dim=256,
        history_cnn_kernel_size=[3, 3],
        history_cnn_filter_size=[64, 128],
        history_cnn_stride_size=[1, 2],
    )
    algorithm = WbtRslRlPpoAlgorithmCfg(
        motion_reconstruction_coef=1.0,
        body_pos_aux_coef=0,
        # L_cycle 与 FSQ codebook 熵正则；默认 0 不改变现有训练，
        # 建议起点：cycle_consistency_coef=0.1, codebook_entropy_coef=0.02
        cycle_consistency_coef=0.5,
        codebook_entropy_coef=0.02,
        # codebook_entropy_temperature=None,  # None → 自适应 1/(L-1)²
        **_SONIC_TABLE4_ALGORITHM,
    )


@configclass
class MIRAX2_1_FlatSonicMultiCriticPPORunnerCfg(MIRAX2_1_FlatSonicPPORunnerCfg):
    """SONIC Table 4 超参 + FSQ/encoder 路径 + 多头 critic（tracking / regularization 分组）。"""

    experiment_name = "MIRAX2.1_flat_sonic_multi_critic"
    policy = RslRlPpoSonicRobotMotionActorCriticCfg(
        init_noise_std=0.05,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[1024, 512, 256, 128],
        critic_head_hidden_dims=[128],
        activation="elu",
        proprio_dim=93,
        history_length=10,
        cmd_per_frame_dim=64,
        cmd_window_len=10,
        token_dim=64,
        fsq_num_levels=32,
        enable_motion_reconstruction=True,
        
        history_encoder_type="cnn",
        history_emb_dim=256,
        history_cnn_kernel_size=[3, 3],
        history_cnn_filter_size=[64, 128],
        history_cnn_stride_size=[1, 2],
    )
    algorithm = RslRlMultiCriticPpoAlgorithmCfg(
        # motion_reconstruction_coef=0.5,
        # body_pos_aux_coef=0,
        # cycle_consistency_coef=0.25,
        # codebook_entropy_coef=0.01,

        motion_reconstruction_coef=0.0,
        body_pos_aux_coef=0,
        cycle_consistency_coef=0.0,
        codebook_entropy_coef=0.0,

        reward_groups=get_tracking_reward_groups(),
        group_weights=get_tracking_group_weights(),
        **_SONIC_TABLE4_ALGORITHM,
    )


@configclass
class MIRAX2_1_FlatSonicAMPPPORunnerCfg(MIRAX2_1_FlatSonicPPORunnerCfg):
    """SONIC PPO + AMP（Wasserstein 判别器风格奖励）。

    专家数据直接复用 ``CommandsCfg.motion`` 的 MotionLoader（同一份 motion_files），
    在算法初始化时按文件采样权重把所有帧离线算出 AMP 观测（root vel/h/grav + joint pos/vel）
    并放进 GPU 上的 pool。训练时每 PPO 迭代后多走 ``num_mini_batches`` 次判别器更新。
    """

    experiment_name = "MIRAX2.1_flat_sonic_amp"
    algorithm = WbtRslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        # motion_reconstruction_coef=1.0,
        # body_pos_aux_coef=0.0,
        # cycle_consistency_coef=0.5,
        # codebook_entropy_coef=0.02,

        motion_reconstruction_coef=0.0,
        body_pos_aux_coef=0,
        cycle_consistency_coef=0.0,
        codebook_entropy_coef=0.0,

        amp_cfg=RslRlAmpCfg(
            command_name="motion",
            amp_reward_coef=0.5,
            hidden_layer_sizes=(1024, 512, 256),
            eta=0.3,
            num_heads=6,
            history_length=6,  # 6 步频间隔 ≈ legged_lab 默认（gap=5 steps，约 100ms@50Hz）
            expert_buffer_size=2_000_000,
            replay_buffer_size=2_000_000,
            learning_rate=1e-3,
            grad_penalty_lambda=5.0,
            num_mini_batches=4,
            batch_size=4096,
            use_normalizer=False,
            amp_root_body_name="base_link",

        ),
        **_SONIC_TABLE4_ALGORITHM,
    )

@configclass
class MIRAX2_1_FlatDancingPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 100000
    save_interval = 500
    experiment_name = "MIRAX2.1_flat_dancing"
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class MIRAX2_1_FlatDancingMultiCriticPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Dancing + 多头 critic（tracking / regularization 分组）。"""

    num_steps_per_env = 24
    max_iterations = 100000
    save_interval = 500
    experiment_name = "MIRAX2.1_flat_dancing_multi_critic"
    empirical_normalization = True
    clip_actions = 20.0
    policy = RslRlPpoMultiCriticActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        critic_head_hidden_dims=[128],
        activation="elu",
    )
    algorithm = RslRlMultiCriticPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        reward_groups=get_tracking_reward_groups(),
        group_weights=get_tracking_group_weights(),
    )