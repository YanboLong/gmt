"""Independent Sonic PPO configuration for A3U."""

from isaaclab.utils import configclass

from whole_body_tracking.rsl_rl.rl_cfg import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlPpoSonicRobotMotionActorCriticCfg,
)


@configclass
class A3USonicPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """A3U Sonic network and PPO settings."""

    num_steps_per_env = 24
    max_iterations = 100000
    save_interval = 500
    experiment_name = "a3u_flat_sonic"
    empirical_normalization = True
    discard_nonfinite_rollouts = True
    clip_actions = 20.0
    policy = RslRlPpoSonicRobotMotionActorCriticCfg(
        init_noise_std=0.05,
        critic_hidden_dims=[1024, 1024, 1024, 1024],
        actor_hidden_dims=[1024, 1024, 1024, 512, 256],
        robot_encoder_hidden_dims=[1024, 1024, 1024, 512, 256],
        motion_ref_decoder_hidden_dims=[1024, 1024, 1024, 512, 256],
        activation="relu",
        proprio_dim=93,
        history_length=10,
        cmd_per_frame_dim=64,
        cmd_window_len=10,
        token_dim=40,
        fsq_num_levels=9,
        enable_motion_reconstruction=False,
        command_encoder_checkpoint_path="",
        freeze_command_encoder=False,
        history_encoder_type="flatten",
        history_emb_dim=64,
        history_cnn_kernel_size=[3, 3],
        history_cnn_filter_size=[64, 128],
        history_cnn_stride_size=[1, 2],
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        entropy_coef_final=0.003,
        entropy_decay_start_iter=20000,
        entropy_decay_iters=10000,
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
        motion_reconstruction_coef=0.0,
        cycle_consistency_coef=0.0,
        codebook_entropy_coef=0.0,
    )


@configclass
class A3USonicV1PPORunnerCfg(A3USonicPPORunnerCfg):
    """Isolate v1 checkpoints while retaining v0's Sonic network/PPO settings."""

    experiment_name = "a3u_flat_sonic_v1"
    # One rollout uses one transform. Merge new samples across ranks after PPO;
    # freeze only after a complete pass of the pool schedule (and >= 4000 iters).
    normalization_until = None
    synchronize_normalization = True
    normalization_freeze_after_coverage = True
    normalization_min_iterations = 4000
    global_episode_metrics = True
