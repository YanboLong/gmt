# SonicRobotMotionActorCritic Architecture

```mermaid
flowchart TB
  classDef input fill:#0f172a,stroke:#38bdf8,color:#e0f2fe,stroke-width:1.5px
  classDef block fill:#111827,stroke:#a78bfa,color:#f5f3ff,stroke-width:1.5px
  classDef core fill:#172554,stroke:#60a5fa,color:#dbeafe,stroke-width:2px
  classDef aux fill:#312e81,stroke:#c4b5fd,color:#ede9fe,stroke-width:1.5px
  classDef out fill:#064e3b,stroke:#34d399,color:#d1fae5,stroke-width:1.5px

  subgraph OBS["Policy Observation: obs = 1570"]
    direction LR
    P["proprio_history<br/>10 frames × 93 = 930<br/>per frame: joint_pos | joint_vel*0.2 | projected_gravity | base_ang_vel | last_action"]:::input
    C["motion_command_window<br/>10 frames × 64 = 640<br/>per frame: joint_pos | joint_vel*0.2 | anchor_ori_b(6)"]:::input
  end

  subgraph TOP["System I/O"]
    direction LR
    RB["Robot<br/>real hardware / sim<br/>execute action<br/>update robot state"]:::out
    S0["Command Sources<br/>mocap<br/>VR<br/>motionPlanner<br/>wholeBodyVLA"]:::input
  end

  subgraph HIST["Proprio History Encoder"]
    direction LR
    H1["reshape<br/>930 → 10 × 93"]:::block
    H2["Conv1d stack<br/>93→64, kernel=3, stride=1<br/>64→128, kernel=3, stride=2"]:::block
    H3["flatten + Linear<br/>128 × 3 = 384 → 256"]:::block
    H4["current frame<br/>93"]:::block
    H5["history feature<br/>current 93 + embedding 256 = 349"]:::block
  end

  subgraph ENC["Robot Motion Encoder E_r"]
    direction LR
    E1["cmd flatten<br/>10 × 64 = 640"]:::core
    E2["MLP<br/>640 → 1024 → 512 → 256 → 256<br/>Linear + SiLU"]:::core
    E3["pre-token<br/>256 → 64"]:::core
    E4["FSQ / STE<br/>token_dim = 64<br/>levels = 32 per dim"]:::core
    Z["motion token<br/>64"]:::core
  end

  subgraph ACT["Control Decoder D_c"]
    direction LR
    A0["actor input<br/>349 + 64 = 413"]:::aux
    A1["MLP<br/>413 → 1024 → 1024 → 512 → 512 → 256 → 256<br/>Linear + SiLU"]:::aux
    A2["action mean<br/>256 → num_actions"]:::out
  end

  subgraph RECON["Motion Ref Decoder D_r (training only)"]
    direction LR
    R1["MLP<br/>64 → 1024 → 512 → 256 → 256<br/>Linear + SiLU"]:::aux
    R2["reconstruct cmd<br/>256 → 640"]:::out
    R3["L_recon = MSE(reconstruct_cmd, cmd_flat)"]:::out
  end

  S0 --> C
  P --> H1 --> H2 --> H3 --> H5
  H1 --> H4 --> H5
  C --> E1 --> E2 --> E3 --> E4 --> Z
  H5 --> A0
  Z --> A0
  A0 --> A1 --> A2
  A2 --> RB
  RB -. proprio feedback .-> P
  Z --> R1 --> R2 --> R3
  C -. target .-> R3

```



## Key Numbers


| Item                    | Value                                      |
| ----------------------- | ------------------------------------------ |
| `obs`                   | `930 + 640 = 1570`                         |
| `proprio_history`       | `10 frames × 93`                           |
| `motion_command_window` | `10 frames × 64`                           |
| `history feature`       | `current 93 + history embedding 256 = 349` |
| `motion token`          | `64`                                       |
| `FSQ levels`            | `32 levels / dimension`                    |
| `actor input`           | `349 + 64 = 413`                           |


## 中文简要说明

这是一个用于整机动作跟踪的 actor-critic 网络。Actor 的输入主要由两部分组成：`proprio_history` 和 `motion_command_window`。`proprio_history` 是 10 帧机器人本体历史状态，每帧包含 `joint_pos`、`joint_vel`、`projected_gravity`、`base_ang_vel` 和 `last_action`；`motion_command_window` 是 10 帧参考动作命令，每帧包含 `joint_pos`、`joint_vel` 和 `anchor_ori_b`。

本体分支先把 `proprio_history` 从 `930` 维还原成 `10 × 93`，再通过 CNN 历史编码器提取 `256` 维历史特征，同时保留当前帧 `93` 维本体状态，最终得到 `349` 维本体特征。

命令分支把 10 帧参考命令展平成 `640` 维，通过 `Robot Motion Encoder E_r` 编码成 `64` 维 motion token。这个 token 会经过 FSQ 量化，每一维有 `32` 个离散等级，用来得到一个紧凑的参考运动表示。

控制解码器 `D_c` 是 Actor 主体，输入为 `349` 维本体特征 + `64` 维 motion token，总计 `413` 维，输出动作均值。训练时会基于这个均值和可学习标准差构造对角高斯分布来采样动作；部署时直接使用动作均值。

Critic 与 Actor 分开，输入 `critic_obs`，输出一个标量 value，用于 PPO 的优势估计和价值函数训练。

训练时还会使用辅助重构分支 `D_r`：它将 `64` 维 motion token 解码回原始的 `640` 维命令窗口，并计算 `L_recon = MSE(reconstruct_cmd, cmd_flat)`。这个损失约束 FSQ token 保留参考动作信息，避免 token 压缩过强或塌缩。

整体训练目标可以理解为：

```text
total_loss = PPO_policy_loss
           + value_loss
           - entropy_bonus
           + motion_reconstruction_coef * L_recon
```

部署时只需要 Actor 主路径：

```text
obs → proprio CNN encoder + motion encoder + FSQ → control decoder → action mean
```

