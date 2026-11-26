# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

from .distillation_cfg import RslRlDistillationAlgorithmCfg, RslRlDistillationStudentTeacherCfg
from .rnd_cfg import RslRlRndCfg
from .symmetry_cfg import RslRlSymmetryCfg

#########################
# Policy configurations #
#########################


@configclass
class RslRlPpoActorCriticCfg:
    """Configuration for the PPO actor-critic networks."""

    class_name: str = "ActorCritic"
    """The policy class name. Default is ActorCritic."""

    init_noise_std: float = MISSING
    """The initial noise standard deviation for the policy."""

    noise_std_type: Literal["scalar", "log"] = "scalar"
    """The type of noise standard deviation for the policy. Default is scalar."""

    actor_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the actor network."""

    critic_hidden_dims: list[int] = MISSING
    """The hidden dimensions of the critic network."""

    activation: str = MISSING
    """The activation function for the actor and critic networks."""


@configclass
class RslRlPpoTransformerActorCriticCfg(RslRlPpoActorCriticCfg):
    """Configuration for the Transformer-based actor-critic networks."""

    class_name: str = "TransformerActorCritic"
    """The policy class name."""

    proprio_dim: int = MISSING
    """本体感受特征维度（单帧）。"""

    history_length: int = 10
    """本体感受历史帧数。"""

    cmd_per_frame_dim: int = MISSING
    """命令窗口中每帧的特征维度。"""

    cmd_window_len: int = 21
    """命令窗口长度（num_past + 1 + num_future）。"""

    emb_dim: int = 128
    """Transformer embedding 维度。"""

    nhead: int = 4
    """注意力头数。"""

    num_layers: int = 2
    """HistoryEncoder 堆叠的 Transformer block 层数。"""

    use_moe: bool = False
    """Actor 是否使用 MoE 增强风格化动作追踪。"""

    num_experts: int = 4
    """MoE 专家数量（仅当 use_moe=True 时生效）。"""

    dropout: float = 0.1
    """Dropout 比率。"""

    use_actor_residual: bool = False
    """若为 True：从预训练 checkpoint 加载 actor 主干，冻结编码器与原 actor，仅训练 critic 与残差 MLP。"""

    pretrained_checkpoint_path: str = ""
    """预训练 ``.pt`` 路径（与 runner.save 格式一致，含 ``model_state_dict``）。仅在 ``use_actor_residual=True`` 时使用。"""

    residual_mlp_hidden_dims: list[int] = [256, 256]
    """残差 MLP 隐层维度。"""

    pretrained_load_strict: bool = False
    """加载预训练权重时是否 strict（新模块 ``residual_mlp`` 通常为 False）。"""

@configclass
class RslRlPpoSonicRobotMotionActorCriticCfg(RslRlPpoActorCriticCfg):
    """SONIC 单路 robot motion 编码 + FSQ + 深 MLP 策略（见 ``sonic_robot_motion_actor_critic``）。

    动作幅值裁剪请使用 :class:`RslRlOnPolicyRunnerCfg` 的 ``clip_actions``，由 ``RslRlVecEnvWrapper`` 在 step 前执行；
    勿在策略网络或 ONNX 导出中再实现一套 clip。
    """

    class_name: str = "SonicRobotMotionActorCritic"
    """策略类名（需在 runner 命名空间中可 ``eval``）。"""

    proprio_dim: int = MISSING
    """本体单帧维度。"""

    history_length: int = 10
    """本体历史帧数。"""

    cmd_per_frame_dim: int = MISSING
    """命令窗口每帧维度（机器人参考运动 g_r）。"""

    cmd_window_len: int = 21
    """命令窗口长度。"""

    token_dim: int = 64
    """FSQ token 维度 D_z。"""

    fsq_num_levels: int = 8
    """FSQ 每维量化级数 L_z。"""

    actor_hidden_dims: list[int] = [2048, 2048, 1024, 1024, 512, 512]
    """控制解码器 𝒟_c 的 Gated MLP 隐层（SONIC Table 3 默认）。"""

    robot_encoder_hidden_dims: list[int] = [2048, 1024, 512, 512]
    """Robot motion encoder E_r 的 Gated MLP 隐层。"""

    motion_ref_decoder_hidden_dims: list[int] = [2048, 1024, 512, 512]
    """运动重构解码器 𝒟_r 的 Gated MLP 隐层。"""

    enable_motion_reconstruction: bool = True
    """是否实例化运动重构解码器 𝒟_r（关闭则无法使用 L_recon）。"""

    freeze_command_encoder: bool = False
    """若为 ``True``，冻结命令编码器 E_r 与 𝒟_r，仅训练控制解码器 𝒟_c、本体历史编码器、critic 与动作噪声。
    适用于两阶段训练：先训 encoder/FSQ，再固定 token 只训 policy。此阶段应将
    ``motion_reconstruction_coef`` / ``cycle_consistency_coef`` / ``codebook_entropy_coef`` 设为 0。"""

    command_encoder_checkpoint_path: str = ""
    """新训练（非 ``--resume``）时，从外部 ``.pt`` 仅加载 ``robot_encoder``（E_r + FSQ）权重。
    与 ``freeze_command_encoder`` 解耦：加载后可继续训练或冻结 encoder。``--resume`` 时忽略此路径。"""

    diag_std_min: float = 1e-3
    """策略对角噪声下界（与 SONIC Table 4 actor std clamp 下限一致）；前向构造 Normal 时强制满足。"""

    diag_std_max: float = 0.5
    """策略对角噪声上界（与 Table 4 上限一致）。"""

    history_encoder_type: str = "flatten"
    """本体历史编码方式：``"flatten"``（默认，向后兼容：原 SONIC 全展平）或 ``"cnn"``（沿时间
    做 1D 卷积压缩为 ``history_emb_dim``，同时把最新帧作为 skip 拼入 actor 输入，缓解当前帧被
    长历史淹没、MLP 对时序顺序无感的问题）。"""

    history_emb_dim: int = 256
    """``history_encoder_type=="cnn"`` 时 CNN encoder 的输出维度。"""

    history_cnn_kernel_size: list[int] | None = None
    """CNN encoder 每层卷积核大小；``None`` 时使用 ``CNNHistoryEncoder`` 默认 ``[4, 3]``。"""

    history_cnn_filter_size: list[int] | None = None
    """CNN encoder 每层通道数；``None`` 时使用默认 ``[32, 16]``。"""

    history_cnn_stride_size: list[int] | None = None
    """CNN encoder 每层步长；``None`` 时使用默认 ``[2, 1]``。"""


@configclass
class RslRlPpoActorCriticRecurrentCfg(RslRlPpoActorCriticCfg):
    """Configuration for the PPO actor-critic networks with recurrent layers."""

    class_name: str = "ActorCriticRecurrent"
    """The policy class name. Default is ActorCriticRecurrent."""

    rnn_type: str = MISSING
    """The type of RNN to use. Either "lstm" or "gru"."""

    rnn_hidden_dim: int = MISSING
    """The dimension of the RNN layers."""

    rnn_num_layers: int = MISSING
    """The number of RNN layers."""


############################
# Algorithm configurations #
############################


@configclass
class RslRlAmpCfg:
    """AMP（Adversarial Motion Priors）风格奖励配置。

    expert AMP 观测直接从 ``MotionCommand.motion_loaders`` 离线计算并按帧权重采样；
    AMP 观测维度自动推断为 ``10 + 2 * num_joints``（root_lin_vel_b/ang_vel_b/h +
    gravity_b + joint_pos/vel）。
    """

    command_name: str = "motion"
    """MotionCommand 在 ``CommandsCfg`` 中的注册名。"""

    amp_reward_coef: float = 1.0
    """风格奖励的全局缩放系数（实际 reward = coef * 2 * clamp(1 - (tanh(η·D)-1)²/4, 0, ∞)）。"""

    hidden_layer_sizes: tuple[int, ...] = (512, 256)
    """判别器 MLP trunk 隐藏层。"""

    eta: float = 0.3
    """tanh 软边界系数 η，论文建议 (0.1, 0.5)。"""

    use_tanh: bool = True
    """是否用 tanh 限制判别器输出（Wasserstein 软边界）。"""

    num_heads: int = 4
    """MoE 头数量。"""

    gate_hidden: int = 128
    """gating MLP 隐藏维度。"""

    gate_temp: float = 1.0
    """gate softmax 温度。"""

    gate_entropy_coef: float = 1e-3
    """gate 输出熵正则系数（鼓励多 head 多样性）。"""

    amp_root_body_name: str | None = None
    """AMP 单帧 root 刚体名；``None`` 时用 ``MotionCommand.cfg.body_names[0]``。
    勿与 ``anchor_body_name``（torso_pitch_link）混用。"""

    history_length: int = 2
    """AMP 观测使用的滚动单帧 buffer 长度；最终 AMP 观测取 ``[oldest, newest]`` 拼接。

    - ``history_length = 2`` → 连续两帧（gap = 1 step）。
    - ``history_length = 6`` → 间隔 5 步两帧（gap = 5 steps），近似 legged_lab 默认。

    专家侧也按相同 ``gap = history_length - 1`` 在 motion 帧序列中错位配对采样，
    保证两侧观测分布完全一致。
    """

    expert_buffer_size: int | None = 200_000
    """expert pool 上限；None 表示保留所有 motion 帧。建议按显存设置。"""

    replay_buffer_size: int = 200_000
    """policy AMP 观测 FIFO 缓冲容量。"""

    learning_rate: float = 1e-3
    """判别器 Adam 学习率。"""

    max_grad_norm: float = 10.0
    """判别器梯度裁剪。"""

    grad_penalty_lambda: float = 5.0
    """弱梯度惩罚权重初值；超类内部按 |E[D_e]−E[D_π]| 自适应缩放。"""

    num_mini_batches: int = 4
    """每个 PPO update 之后训练判别器的 mini-batch 次数。"""

    batch_size: int = 1024
    """判别器 mini-batch 大小（expert / policy 各取该尺寸）。"""

    use_normalizer: bool = True
    """是否用 EmpiricalNormalization 同时归一化 expert / policy 观测。"""


@configclass
class RslRlPpoAlgorithmCfg:
    """Configuration for the PPO algorithm."""

    class_name: str = "PPO"
    """The algorithm class name. Default is PPO."""

    optimize_input_grad: bool = False
    """Skip input cloning/backward when the input-gradient penalty is inactive."""

    batch_finite_checks: bool = False
    """Aggregate finite flags and logging scalars on-device, retaining anomaly handling."""

    prune_unused_buffers: bool = False
    """Omit unused next-critic and auxiliary clean-command rollout buffers."""

    num_learning_epochs: int = MISSING
    """The number of learning epochs per update."""

    num_mini_batches: int = MISSING
    """The number of mini-batches per update."""

    learning_rate: float = MISSING
    """The learning rate for the policy."""

    """Actor（策略）学习率。SONIC Table 4: 2e-5。"""

    critic_learning_rate: float | None = None
    """Critic 学习率；``None`` 表示与 ``learning_rate`` 相同。SONIC Table 4: 1e-3。"""

    schedule: str = MISSING
    """The learning rate schedule."""

    gamma: float = MISSING
    """The discount factor."""

    lam: float = MISSING
    """The lambda parameter for Generalized Advantage Estimation (GAE)."""

    entropy_coef: float = MISSING
    """The coefficient for the entropy loss."""

    entropy_coef_final: float | None = None
    """熵系数线性衰减的终值；``None`` 表示全程使用 ``entropy_coef``。"""

    entropy_decay_start_iter: int = 0
    """从第几个 PPO 迭代开始衰减（按全局迭代数，续训时接着算）。"""

    entropy_decay_iters: int = 0
    """从 ``entropy_coef`` 线性降到 ``entropy_coef_final`` 所用的迭代数；0 表示到起点立即切换。"""

    desired_kl: float = MISSING
    """The desired KL divergence."""


    adaptive_lr_min: float = 5e-5
    """``schedule=='adaptive'`` 时 actor 学习率下限。SONIC Table 4: 1e-5。"""

    adaptive_lr_max: float = 1e-2
    """``schedule=='adaptive'`` 时 actor 学习率上限。SONIC Table 4: 2e-4。"""

    actor_std_clamp_min: float | None = None
    """训练中对 ``policy.std`` 的下界；``None`` 表示不裁剪。SONIC: 0.001。"""

    actor_std_clamp_max: float | None = None
    """训练中对 ``policy.std`` 的上界；``None`` 表示不裁剪。SONIC: 0.5。"""


    max_grad_norm: float = MISSING
    """The maximum gradient norm (applied to actor parameters)."""

    max_grad_norm_critic: float | None = None
    """Critic 的独立梯度范数裁剪阈值；``None`` 表示与 actor 共用 ``max_grad_norm``。

    建议当 ``max_grad_norm`` 压得较狠（如 SONIC 的 0.1）时设置一个更大的值（如 1.0），
    避免 critic 梯度被 actor 的 clip 尺度所带偏。"""

    value_loss_coef: float = MISSING
    """The coefficient for the value loss."""

    use_clipped_value_loss: bool = MISSING
    """Whether to use clipped value loss."""

    clip_param: float = MISSING
    """The clipping parameter for the policy."""

    normalize_advantage_per_mini_batch: bool = False
    """Whether to normalize the advantage per mini-batch. Default is False.

    If True, the advantage is normalized over the entire collected trajectories.
    Otherwise, the advantage is normalized over the mini-batches only.
    """
    
    motion_reconstruction_coef: float = 0.0
    """SONIC L_recon 系数。>0 且策略实现 ``motion_reconstruction_loss`` 时，
    在 PPO 的 ``update()`` 中与 surrogate / entropy 一并反传。默认 0 不改变现有实验。"""

    cycle_consistency_coef: float = 0.0
    """L_cycle = ‖z − E(D(z))‖² + ‖g − D(E(D(z)))‖² 的系数。
    >0 且策略实现 ``cycle_consistency_loss`` 时启用，强化 encoder/decoder 的可逆性。
    建议起点 0.05~0.2（一般弱于 L_recon），过大易压缩 token 表达力。"""

    codebook_entropy_coef: float = 0.0
    """FSQ codebook 利用率熵正则系数。``0`` 时不计算该项 loss；``>0`` 且策略实现
    ``codebook_entropy_loss`` 时启用，通过对 pre-FSQ tanh(z) 做软分配并最大化 batch
    边缘分布的归一化熵 ``H/log(L)``，缓解某些 token 维度退化（始终落在少数离散级）。
    建议起点 0.01~0.05。"""

    codebook_entropy_temperature: float | None = None
    """``codebook_entropy_loss`` 软分配温度 τ；``None`` 时按 ``1/(L−1)²`` 自适应，
    例如 L=8 → τ≈0.020、L=32 → τ≈0.001。"""


    rnd_cfg: RslRlRndCfg | None = None
    """The configuration for the Random Network Distillation (RND) module. Default is None,
    in which case RND is not used.
    """

    amp_cfg: RslRlAmpCfg | None = None
    """AMP（Adversarial Motion Priors）风格奖励配置；非空时算法应改为 ``AMPPPO``。"""


#########################
# Runner configurations #
#########################


@configclass
class RslRlOnPolicyRunnerCfg:
    """Configuration of the runner for on-policy algorithms."""

    seed: int = 42
    """The seed for the experiment. Default is 42."""

    device: str = "cuda:0"
    """The device for the rl-agent. Default is cuda:0."""

    num_steps_per_env: int = MISSING
    """The number of steps per environment per update."""

    max_iterations: int = MISSING
    """The maximum number of iterations."""

    empirical_normalization: bool = MISSING
    """Whether to use empirical normalization."""

    normalization_until: int | None = 100_000_000
    synchronize_normalization: bool = False
    normalization_freeze_after_coverage: bool = False
    normalization_min_iterations: int = 4000
    global_episode_metrics: bool = False

    discard_nonfinite_rollouts: bool = False
    """Discard and retry a rollout if simulator observations or rewards become non-finite."""

    max_consecutive_discarded_rollouts: int = 5
    """Stop after this many consecutive invalid rollouts instead of retrying forever."""

    policy: RslRlPpoActorCriticCfg | RslRlDistillationStudentTeacherCfg = MISSING
    """The policy configuration."""

    algorithm: RslRlPpoAlgorithmCfg | RslRlDistillationAlgorithmCfg = MISSING
    """The algorithm configuration."""

    clip_actions: float | None = None
    """The clipping value for actions. If ``None``, then no clipping is done.

    .. note::
        This clipping is performed inside the :class:`RslRlVecEnvWrapper` wrapper.
    """

    save_interval: int = MISSING
    """The number of iterations between saves."""

    experiment_name: str = MISSING
    """The experiment name."""

    run_name: str = ""
    """The run name. Default is empty string.

    The name of the run directory is typically the time-stamp at execution. If the run name is not empty,
    then it is appended to the run directory's name, i.e. the logging directory's name will become
    ``{time-stamp}_{run_name}``.
    """

    logger: Literal["tensorboard", "neptune", "wandb", "swanlab"] = "tensorboard"
    """The logger to use. Default is tensorboard."""

    swanlab_project: str = "gmt"
    swanlab_workspace: str | None = None
    swanlab_mode: Literal["online", "offline", "disabled"] | None = None
    swanlab_run_id: str | None = None
    swanlab_logdir: str | None = None

    neptune_project: str = "isaaclab"
    """The neptune project name. Default is "isaaclab"."""

    wandb_project: str = "isaaclab"
    """The wandb project name. Default is "isaaclab"."""

    resume: bool = False
    """Whether to resume. Default is False."""

    init_checkpoint: str | None = None
    """Initialize policy/value and normalizers, with new optimizers/sampling and iteration 0."""

    iterations_are_total: bool = False
    """Treat max_iterations as the final experiment iteration, including manual resume."""

    load_run: str = ".*"
    """The run directory to load. Default is ".*" (all).

    If regex expression, the latest (alphabetical order) matching run will be loaded.
    """

    load_checkpoint: str = "model_.*.pt"
    """The checkpoint file to load. Default is ``"model_.*.pt"`` (all).

    If regex expression, the latest (alphabetical order) matching file will be loaded.
    """
