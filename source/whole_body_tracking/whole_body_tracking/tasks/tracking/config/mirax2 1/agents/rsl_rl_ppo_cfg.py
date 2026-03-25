from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from whole_body_tracking.rsl_rl.rl_cfg import RslRlPpoTransformerActorCriticCfg


@configclass
class MIRAX2_1_FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 60000
    save_interval = 500
    experiment_name = "MIRAX2.1_flat"
    empirical_normalization = True
    policy = RslRlPpoTransformerActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        # Transformer 参数
        proprio_dim=93,             # 本体感受单帧维度：ang_vel(3)+joint_pos(N)+joint_vel(N)+action(N)
        history_length=10,          # 历史帧数
        cmd_per_frame_dim=64,       # 命令每帧维度：anchor_ori_b(6)+joint_pos(N)+joint_vel(N)
        cmd_window_len=10,          # 命令窗口 = 5(past) + 1(current) + 10(future)
        emb_dim=128,
        nhead=4,
        num_layers=3,
        dropout=0.0,
        use_moe=True,
        num_experts=4,
    )
    # policy = RslRlPpoTransformerActorCriticCfg(
    #     class_name="Transformer1ActorCritic",
    #     init_noise_std=1.0,
    #     actor_hidden_dims=[512, 256, 128],
    #     critic_hidden_dims=[512, 256, 128],
    #     activation="elu",
    #     # Transformer 参数
    #     proprio_dim=84,             # 本体感受单帧维度：ang_vel(3)+joint_pos(N)+joint_vel(N)+action(N)
    #     history_length=10,          # 历史帧数
    #     cmd_per_frame_dim=60,       # 命令每帧维度：anchor_ori_b(6)+joint_pos(N)+joint_vel(N)
    #     cmd_window_len=10,          # 命令窗口 = 5(past) + 1(current) + 10(future)
    #     emb_dim=192,
    #     nhead=6,
    #     num_layers=4,
    #     dropout=0.0,
    #     use_moe=True,
    #     num_experts=4,
    # )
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


LOW_FREQ_SCALE = 0.5


@configclass
class MIRAX2_1_FlatLowFreqPPORunnerCfg(MIRAX2_1_FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = round(self.num_steps_per_env * LOW_FREQ_SCALE)
        self.algorithm.gamma = self.algorithm.gamma ** (1 / LOW_FREQ_SCALE)
        self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)
