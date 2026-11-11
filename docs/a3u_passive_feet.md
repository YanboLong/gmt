# A3U 被动足结构与训练实现说明

更新日期：2026-10-30。本文对应 GMT 全部 A3U 任务共用的被动足实现。

**当前实现是在原有 29 个主动关节之外，给左右脚各增加一个前掌关节和一个脚趾关节。四个新增关节参与仿真，但不接收策略动作；它们由接触力、弹簧、阻尼和机器人整体运动共同驱动。** Actor 仍输出 29 维动作。SuperMimic 的世界模型和 Critic 接入完整物理状态；Sonic/PPO 保留原有观测协议。

这里描述的是仓库中的仿真模型。参数来自本地 `supermimic` 仓库的 `6a9ba333d91fd05e2c919a76ecb9584d8267f9c9`，来源记录见 [provenance.json](../source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive/provenance.json)。不能把这些数值直接视为已经完成 A3U 真机辨识的参数。

## 1. 哪些任务使用被动足

当前全部六个 A3U 任务使用同一套被动足资产：

- `Tracking-Flat-A3U-Sonic-v0`：Sonic/PPO，本体历史与动作仍只包含 29 个主动关节。
- `Tracking-Flat-A3U-SuperMimic-v0`：保留原 99 维本体、730 维命令和连续运动编码。
- `Tracking-Terrain-A3U-SuperMimic-v0`：在原协议上保留独立深度分支。
- `Tracking-Terrain-A3U-SuperMimic-gmt-v0`：GMT FSQ 协议、独立深度分支和地形参考适配。

- `Tracking-Flat-A3U-SuperMimic-gmt-v0`：普通运动跟踪，包含被动足、域随机化、推力和数值防护；没有随机倒地初始化、恢复奖励或恢复宽限。
- `Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0`：在上述基础上加入跌倒起身训练，默认 15% 的 reset 使用倒地姿态，并有 3 秒恢复宽限。

所有任务均使用 `Physics=mujoco`、MuJoCo contacts、1 ms 物理步长、20 次 decimation、20 ms 策略周期。以下网络维度和 133 维域随机化上下文主要描述 GMT 协议任务；非 GMT SuperMimic 的世界模型也预测 33 个关节，但保留 33 维原上下文；Sonic/PPO 没有世界模型。

地形参考使用新模型的后掌、前掌与脚趾碰撞体，在被动关节自然角为零时构造足底采样。IK 只修改 12 个主动腿关节。Sonic 的接触奖励允许前掌和脚趾触地，电机加速度/能耗只统计主动关节，关节限位仍包含被动关节。

**被动足和跌倒起身是两项独立功能。** 前者改变机器人动力学；后者改变初始化分布、奖励与终止条件。普通跟踪任务不需要启用跌倒起身，就能使用被动足。

任务配置入口见 [gmt_env_cfg.py](../source/whole_body_tracking/whole_body_tracking/tasks/supermimic/gmt_env_cfg.py)。

## 2. 足部结构发生了什么变化

### 2.1 每只脚是三个串联部分

原有踝关节仍然由策略控制。踝 roll 连杆承载后足，后面串联两个被动关节：

```mermaid
flowchart LR
    A[踝 pitch 主动关节] --> B[踝 roll 主动关节及后足]
    B -->|前掌被动铰链| C[前掌连杆]
    C -->|脚趾被动铰链| D[脚趾连杆]
```

左右脚的新增关节名称和 GMT 仿真数组索引如下，索引从 0 开始：

```text
0 ... 28  原有 JOINT_ORDER 中的 29 个主动关节
29        left_foot_forefoot_joint
30        left_foot_toe_joint
31        right_foot_forefoot_joint
32        right_foot_toe_joint
```

对应新增连杆是 `left_foot_forefoot_Link`、`left_foot_toe_Link`、`right_foot_forefoot_Link`、`right_foot_toe_Link`。这里增加的四个自由度都在脚部，与头部两个自由度无关。

**这个顺序是 GMT 明确配置的 `SIM_JOINT_ORDER`，不能当作原始 MJCF 的树遍历顺序。** 从 MuJoCo 的 `qpos/qvel` 读取或写入时，应根据关节名称取得地址，不能直接假定末尾四列就是被动足。

### 2.2 转轴与安装位置

四个关节都是绕各自局部 Y 轴旋转的铰链，模型中的 `axis="0 1 0"`。它们允许脚沿前后方向弯折，没有增加足部侧向 roll 或 yaw 柔性。

左右前掌连杆相对踝 roll 连杆的位置均为 `[0.09, 0, -0.055] m`；脚趾连杆相对前掌连杆的位置为 `[0.05, 0, 0] m`。这些是父连杆坐标系中的偏移，不能直接当作世界坐标。

模型中左右新增连杆的质量略有不同：

- 左前掌 `0.0668016 kg`，左脚趾 `0.0269008 kg`。
- 右前掌 `0.0675359 kg`，右脚趾 `0.0280015 kg`。

每个连杆还有独立的质心、惯性主轴和惯量张量，均保存在资产中。这里只列新增连杆质量，并不表示整机质量在旧模型上直接增加这些数值；足部资产也重新划分了后足、前掌和脚趾。

### 2.3 碰撞也跟着分段

每只脚的后足、前掌和脚趾分别承载自己的碰撞形状：后足 8 个、前掌 4 个、脚趾 5 个，以 capsule 和 box 为主。视觉 mesh 的 `contype/conaffinity` 为零，不负责这部分接触。

因此脚趾弯曲时，其碰撞体也会随脚趾连杆运动；这不只是渲染模型变形。模型还排除了同侧相邻足部连杆及指定膝、踝连杆之间的碰撞，避免结构内部相邻部分产生不合理自碰撞。接触行为应以碰撞体为准，不能仅看外观 mesh。

完整结构见 [被动足 MJCF](../source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive/mjcf/a3u_29dof.xml)。文件名仍叫 `a3u_29dof.xml`，其中的 29 指主动控制维度；实际包含 33 个单轴关节。

## 3. 被动关节怎样产生力矩

### 3.1 弹簧与阻尼

当前模型使用线性扭转弹簧和线性黏性阻尼，其关节力矩可写成：

```text
τ_passive = -k × (q - q0) - d × dq

q   ：关节角，rad
dq  ：关节角速度，rad/s
q0  ：弹簧自然角，rad
k   ：扭转刚度，N·m/rad
d   ：阻尼系数，N·m·s/rad
τ   ：力矩，N·m
```

弹簧偏离自然角时产生回正力矩，阻尼抵抗转动。被动关节没有策略指定的姿态目标，但仍会受到这两种力矩。MuJoCo 将这类与位置、速度有关的力放在被动力中计算，见 [Passive forces](https://mujoco.readthedocs.io/en/stable/computation/index.html#passive-forces)。

当前左右前掌使用相同参数，左右脚趾也使用相同参数：

```yaml
前掌关节:
  stiffness: 2396.666          # N·m/rad
  damping: 1.51683722          # N·m·s/rad
  armature: 0.0001            # kg·m²
  springref: 0                # rad
  hard_range: [-0.0660609, 0.0660609]  # 约 ±3.785°

脚趾关节:
  stiffness: 27.58407         # N·m/rad
  damping: 0.0686125693        # N·m·s/rad
  armature: 0.00003           # kg·m²
  springref: 0                # rad
  hard_range: [-0.230582, 0.230582]    # 约 ±13.211°
```

以上为名义值，训练域随机化会改变其中的阻尼和 armature，详见第 8 节。`hard_range` 是 MJCF 物理限位；训练使用的软限位另受继承的 `soft_joint_pos_limit_factor=0.9` 影响。

按这些参数计算，静止时前掌偏转 1° 的弹簧力矩约为 `41.83 N·m`，脚趾偏转 1° 约为 `0.4814 N·m`，方向均指向零位。当前 MJCF 的 CPU `mj_forward` 读回与这两个计算值一致。它说明前掌是小角度、高刚度关节，脚趾则更柔软、活动范围更大。

承重时，弹簧力矩需要与外部接触力矩等共同平衡，所以 `springref=0` 不代表站立时实际角度必须等于零，更不代表每个仿真步都把关节角强行归零。

### 3.2 armature 和连杆惯量不是同一项

`armature` 是加到关节自由度上的附加惯量，连杆质量和惯量张量仍单独参与整机惯性矩阵。被动足设置了小的非零 armature，也不等于足部有电机。其物理解释需要结合真实机构，不能仅凭字段名称推断硬件组成。字段定义见 [MuJoCo joint armature](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-armature)。

理解数值响应时可以用单关节近似：

```text
J_eff × ddq + d × dq + k × (q - q0) ≈ τ_external
ω_n ≈ sqrt(k / J_eff)
```

这里 `J_eff` 包含姿态相关的连杆、子树及附加惯量，不能只取 armature。刚度较大、有效惯量较小时，系统的响应时间更短，对积分步长更敏感。

### 3.3 力矩上限不要混淆

MJCF 中这四个关节都写有 `actuatorfrcrange="-20 20"`；GMT 的被动关节 actuator 配置另有前掌 `joint_effort_limit=400`、脚趾 `100`、`joint_velocity_limit=20`。这些字段不表示策略向被动足输出上述力矩。

MuJoCo 的 `actuatorfrcrange` 限制的是作用到关节上的执行器合力，不是原生弹簧力矩的通用裁剪器，见 [joint actuatorfrcrange](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-actuatorfrcrange)。例如前掌 1° 时的原生弹簧力矩已经大于 20 N·m。不能用该字段推导被动弹簧的最大承载力。

## 4. 为什么配置里的 stiffness 和 damping 都是零

[a3u_passive.py](../source/whole_body_tracking/whole_body_tracking/robots/a3u_passive.py) 中有：

```python
A3U_PASSIVE_CFG.actuators["passive_foot_springs"] = ImplicitActuatorCfg(
    joint_names_expr=PASSIVE_JOINT_NAMES,
    ...,
    stiffness=0.0,
    damping=0.0,
    ...,
)
```

这里设置的是 **actuator 的位置／速度 PD 增益**。资产中还有独立的原生弹簧刚度和阻尼。当前 IsaacLab Newton 后端中，对应关系是：

- actuator `stiffness` → `joint_target_ke`，用于 PD。
- actuator `damping` → `joint_target_kd`，用于 PD。
- 原生黏性阻尼 → `joint_damping`，在 IsaacLab 数据接口中通过 `joint_viscous_friction_coeff` 读取。
- 原生被动刚度进入 MuJoCo 的 passive stiffness 数据。

当前配置没有覆盖 `viscous_friction`，因此初始化会保留资产中的原生阻尼。上述映射已核对当前 `gmt_newton` 环境的 `isaaclab_newton/assets/articulation/articulation_data.py` 和 actuator 参数解析代码。

**PD 设为零，是为了避免在资产的原生弹簧之外，再叠加一套相同的回正弹簧。** 如果同时设置非零 PD，并把目标固定在零位，总回正力矩会同时包含原生弹簧和 PD，两者叠加会改变原定动力学。

这也解释了为什么配置中仍然有一个名为 `passive_foot_springs` 的 actuator 组：它承担关节属性配置和框架管理，并不代表这四个关节进入 Actor 动作空间。

## 5. 训练实际使用哪个模型

被动足资产集中放在：

```text
source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive/
├── mjcf/a3u_29dof.xml
├── meshes/...
├── usd/a3u_29dof_mjcf/a3u_29dof.usda
├── usd/a3u_29dof_mjcf/payloads/...
├── provenance.json
└── UPSTREAM_LICENSE
```

训练仿真通过 `A3U_PASSIVE_CFG` 加载上面的 USD，并显式选择 `Physics=mujoco` variant。可微 FK 通过 `PassiveA3UKinematics` 读取同一资产包中的 MJCF。训练时不是每一步重新加载 MJCF：MuJoCo 在构造 FK 时解析模型，后续 FK、奖励及世界模型梯度计算使用 Torch。

被动足配置由 `A3U_CFG.copy()` 生成，原有 29 个主动关节的 PD、动作缩放及默认姿态继续继承；新增四个关节初始角度为零。动作配置显式选择原有 `JOINT_ORDER`，并保持其顺序。

**改 MJCF 不会自动修改已经导出的 USD。** 改动几何、关节、质量、弹簧或限位后，需要同步重建／更新 USD 并核对两者；否则可能出现“世界模型 FK 使用新 MJCF、真实训练仿真使用旧 USD”的不一致。

`PassiveA3UKinematics.asset_hash` 对整个被动足资产目录中的文件计算摘要。即使只改来源说明文件，也可能改变 checkpoint 的资产摘要。模型修改后应作为新的资产版本处理，不要为了继续加载旧 checkpoint 而跳过资产检查。

## 6. 为什么物理步长改成 1 ms

两个平地被动足任务当前采用：

```text
后端              Newton MuJoCo-Warp
积分器            implicitfast
碰撞管线          use_mujoco_contacts=True
sim.dt            0.001 s
decimation        20
控制周期          0.001 × 20 = 0.02 s，即 50 Hz
Newton num_substeps 1
njmax             1024
collision_cfg     None
```

新增足部连杆比较轻，尤其前掌弹簧刚度高。较细的物理时间步用于解析接触、弹簧回弹和轻质连杆的快速运动，降低粗时间步下的数值问题。这是参考提交同步过来的积分选择，并不意味着仅凭 1 ms 就能保证任意接触状态都稳定。

这里的 20 次物理推进由环境 `decimation` 完成，不能再把 Newton `num_substeps` 设置成 20 作为同一件事重复配置。策略仍每 20 ms 输出一次动作，世界模型仍预测下一次控制时刻的状态。

相对于原来每控制周期 4 个 5 ms 物理步，仿真调用次数变为 5 倍，**不代表整轮训练时间必然变为 5 倍**：采集、世界模型训练、想象和 Critic 更新占比不同。新增状态也会增加一部分模型、FK 和回放开销，具体吞吐需要在相同环境数、网络、数据与硬件下测量。

`njmax` 是约束容量配置，不是弹簧刚度或接触精度参数。被动足配置要求至少 1024；容量不足与积分不稳定是两类不同问题。

## 7. Actor、世界模型、Critic 分别知道什么

### 7.1 Actor 输入输出保持不变

单帧本体观测仍是 93 维：

```text
29 主动关节角
+ 29 主动关节速度 × 0.05
+ 3 骨盆坐标系投影重力
+ 3 骨盆坐标系角速度
+ 29 上一动作
= 93
```

10 帧本体历史为 930 维。运动命令为当前及后续共 10 帧，每帧包含主动关节角 29、主动关节速度 29、相对 torso 朝向 6 维，共 `10 × 64 = 640` 维。运动编码器输出 40 维 FSQ token，decoder 输入 `930 + 40 = 970` 维，输出 29 维动作。

Actor 不直接读取被动足角度、速度或动力学随机化真值。因此部署协议不要求额外提供四个被动足传感器读数。足部形变对身体产生的影响会反映在主动关节和 IMU 历史中，但这不等于代码额外实现了被动关节状态估计器。

### 7.2 世界模型必须预测被动足状态

完整训练状态变为 108 维：

```text
q[33] + dq[33] + pelvis 位姿及速度[13] + previous_action[29] = 108
```

其中 pelvis 的 13 维包括位置 3、xyzw 四元数 4、世界系线速度 3、世界系角速度 3。除上一动作以外的物理状态是 79 维。

世界模型输入为：

```text
航向不变状态特征 79 + 动作 29 + 环境参数 ξ 133 = 241
```

79 维状态特征由 pelvis 高度 1、去除航向后的旋转 6D、机体系线／角速度各 3、全部 33 个关节的角度和速度组成。它与“79 维原始物理状态”数值维度相同，但含义、排列并不相同。

世界模型输出 78 维增量：位置 3、旋转增量 3、线速度增量 3、角速度增量 3、全部关节角增量 33、关节速度增量 33。四元数通过旋转增量更新，不是直接预测四个独立分量。组装下一状态时，上一动作字段直接写入已执行的 29 维动作。

训练依然使用 8 步自回归窗口，每步 20 ms，总预测跨度 160 ms。8 步不是 8 个 1 ms 物理子步。真实回放中的被动足 q/dq 是世界模型的监督信号，想象时则由世界模型继续预测。

原因是：即使主动关节和身体姿态相同，足部形变、回弹速度不同，后续接触响应也可能不同。如果把这些状态从世界模型输入中删掉，相同输入就可能对应不同的下一状态。

### 7.3 Critic 使用特权信息

Critic 使用完整状态特征、跟踪误差、环境参数和未来参考，输入由原来的 1002 维增加为 1022 维：

```text
状态特征 79
+ 主动关节误差 29
+ 14 个跟踪刚体位置误差 42
+ torso 位置及朝向误差 9
+ 环境参数 133
+ 10 帧 Critic 运动命令 730
= 1022
```

Actor 仍使用可部署的观测；世界模型和 Critic 使用仿真中的完整信息。维度定义见 [gmt_state.py](../source/whole_body_tracking/whole_body_tracking/supermimic/gmt_state.py)，模型实现见 [gmt_models.py](../source/whole_body_tracking/whole_body_tracking/supermimic/gmt_models.py) 和 [models.py](../source/whole_body_tracking/whole_body_tracking/supermimic/models.py)。

## 8. 被动足怎样参与域随机化

环境参数 ξ 从 121 维变为 133 维：

```text
接触摩擦                    1
主动关节目标零偏           29
torso 质心偏移              3
34 个运动连杆 log 质量比   34
33 个关节 log armature 比  33
33 个关节 log 摩擦倍率     33
合计                      133
```

最后四个关节的动力学也参与记录，而目标零偏仍只作用于 29 个主动关节。被动弹簧的自然角不会被电机零偏随机化带走。

默认设置对被动足的具体影响是：

- 新增足部连杆质量乘 `0.9～1.1`，惯量张量乘相同倍率。
- 被动关节 armature 乘 `0.9～1.1`；它们不属于 ankle/waist 的扩大范围匹配项。
- 原生黏性阻尼乘 `1～3`。前掌阻尼因此约为 `1.51684～4.55051 N·m·s/rad`，脚趾约为 `0.068613～0.205838 N·m·s/rad`。
- 原本为零的干摩擦仍然为零。对这类只有黏性阻尼的关节，ξ 中的摩擦倍率使用实际黏性阻尼倍率，不会错误记成 1。
- 原生弹簧刚度、自然角和关节限位当前不做域随机化。

以上动力学在启动时采样并验证物理属性读回。普通 play/evaluation 默认关闭域随机化，使用名义参数。实现见 [gmt_randomization.py](../source/whole_body_tracking/whole_body_tracking/supermimic/gmt_randomization.py) 和 [gmt_mdp.py](../source/whole_body_tracking/whole_body_tracking/tasks/supermimic/gmt_mdp.py)。

如果以后增加弹簧刚度随机化，需要同时考虑世界模型条件输入：当前 ξ 没有独立的刚度倍率字段，只改仿真刚度会引入未记录的动力学变化。

## 9. 参考动作、奖励和初始化如何处理

### 9.1 参考动作仍然只需要主动 29 关节

不需要给现有 NPZ 追加四列被动足动作。`reference_joint_names` 明确使用原有主动关节名称，`ReferenceBank` 在构造完整状态时为四个被动关节补零角度和零速度。

这些补零值是参考状态的定义，不是每步发给仿真器的被动关节位置命令。真实被动关节可以在接触中偏转，策略不直接控制它们。

### 9.2 普通任务从参考位姿启动

各任务的 motion command 读取参考 root 和主动关节 q/dq，按原配置加入主动关节噪声、root 噪声和校准偏移；四个被动关节在 reset 时置为零角度、零速度。之后由物理仿真推进，代码不会每步把它们归零。平地 GMT 使用 `PassiveMotionCommand`，地形任务还会调整参考足底高度。

专门的 fall-recovery 任务可在倒地 reset 中为全部 33 个关节采样硬限位内姿态，并按完整碰撞几何调整 root 高度，使最低点位于地面上方 1 cm。该逻辑只属于恢复任务。

### 9.3 没有新增“脚趾跟踪零位”的奖励

SuperMimic 仍使用六项跟踪奖励、动作变化率惩罚和关节限位惩罚。GMT 协议的跟踪锚点是 `torso_Link`，原版 SuperMimic 保留 pelvis 锚点；14 个跟踪刚体中有左右 `ankle_roll_Link`，没有新增前掌、脚趾连杆。Sonic/PPO 保留自己的奖励项，并允许新增前掌、脚趾正常触地；关节加速度和电机功率惩罚只统计主动关节。

因此：

- `error_joint_pos`、`error_joint_pos_rms` 等关节跟踪指标只统计主动 29 关节。
- MPJPE 仍来自原有 14 个跟踪刚体，不直接度量脚趾形变。
- `joint_limit` 惩罚检查全部 33 个关节，包括被动关节软限位。
- 没有显式要求被动足始终贴合零角度参考，也没有新增“被动足能量”奖励。

被动足仍会通过接触、身体运动和关节限位影响回报；它不是一条单独的奖励项。

## 10. 数值防护与被动足的关系

新增轻质、高刚度结构后，需要认真检查数值状态；数值防护的作用是阻止异常样本污染训练，而不是改变弹簧方程。

全部五个 SuperMimic 任务都启用了：

1. 非有限动作／状态检测。异常行结束 episode，奖励与跟踪诊断清理为有限值。
2. `physics_valid=False` 标记。回放保留有限占位，但无效转移不进入世界模型归一化、有效窗口损失或想象起点。
3. 回报采样防护。限制异常回报和 logits 的范围，修复非法历史值，避免概率计算被 NaN/Inf 或极端数值破坏。

普通任务仍从第一步执行相对参考锚点的高度／倾斜终止，没有恢复宽限。恢复任务的宽限也不会放过非有限物理状态。

所有 SuperMimic 任务都记录 `Episode_Termination/physics_invalid`；平地 GMT 还记录 `physics_invalid_steps` 和采样数值修复计数。默认没有逐关节打印四个被动足的角度、速度、弹簧力矩和限位接触率。若要判断弹簧是否过硬、是否频繁打限位，需要单独采集这些量，不能仅看平均 reward 或 MPJPE。

## 11. 对 checkpoint、ONNX、RKNN 和部署的影响

### 11.1 旧 checkpoint 为什么不能直接续训

被动足使世界模型输入／输出从 `221/70` 变成 `241/78`，Critic 输入从 1002 变成 1022，完整状态从 100 变成 108，资产摘要也发生变化。旧 29 模拟关节 SuperMimic checkpoint 不能作为当前被动足任务的完整 resume；原协议的历史 ONNX 导出仍支持。Sonic 的策略输入/输出尺寸不变，但已有 rigid-foot 训练对应的机器人动力学不同，不能视为相同环境的精确恢复。

普通任务与恢复任务还具有不同的任务 contract、数学模块和回放字段，也不能互相当作同一任务严格恢复。旧 29 关节 GMT checkpoint 的原协议 ONNX 导出路径仍保留。

### 11.2 导出的 Actor 接口没有扩大

两个平地被动足任务的 Actor 都保留 `supermimic_gmt_v1` 协议：

- full：输入 1570，即本体历史 930 + 运动命令 640；输出动作 29。
- encoder：输入运动命令 640；输出 FSQ token 40。
- decoder：输入本体历史 930 和 token 40；输出动作 29。

世界模型和 Critic 不进入这些部署推理图。训练保存 checkpoint 时沿用现有 full/split ONNX 及 RKNN 转换、最新文件保留逻辑；被动足不另建一套导出入口。

这套 FSQ 协议不能因名称都叫 SuperMimic，就标记成旧的 `supermimic_v2` controller 协议。`export_deploy.py` 对 GMT 任务要求使用 `--onnx_only`，避免生成错误的旧版控制器配置。

### 11.3 sim2sim 需要对应的物理足部

Actor 的输出只发给 29 个主动关节。仿真中的四个被动关节保留原生弹簧和阻尼，不追加四个策略动作，也不通过每步覆盖 qpos 来锁死。

若把被动足训练策略放进一个刚性整脚模型，ONNX 可能正常推理，但接触动力学已经改变。要隔离策略与部署代码问题，sim2sim 应先使用相同的足部拓扑、碰撞、质量、弹簧、阻尼、armature 和控制周期，再比较不同模型的表现。

真机上是否需要进一步调整这些参数，取决于实际足部机构及辨识结果。观测协议不要求读取被动足编码器，不等于仿真参数已经与真机一致。

## 12. 使用与核对命令

以下命令在仓库根目录、已安装 GMT 依赖的 Python 环境中运行。

只检查普通被动足任务配置，不启动仿真：

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file data/ --num_envs 8 --viz none --check
```

普通跟踪训练示例；1024 是示例环境数，不是被动足模型规定的数量：

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file data/ \
  --num_envs 1024 --max_iterations 320000 \
  --logger tensorboard --viz none
```

需要跌倒起身训练时，将任务 ID 改为 `Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0`。日志分别写入 `logs/rsl_rl/a3u_flat_supermimic_gmt/` 和 `logs/rsl_rl/a3u_flat_supermimic_gmt_fall_recovery/`。

直接从一个 checkpoint 导出 full/split ONNX：

```bash
python scripts/supermimic/export_deploy.py \
  --checkpoint /absolute/path/model_XXXXX.pt \
  --onnx_only --output /absolute/path/exported
```

上述手动命令只执行 ONNX 导出。手动 RKNN 转换使用仓库现有 [convert_onnx_to_rknn.py](../tools/convert_onnx_to_rknn.py)，依赖准备使用 [setup_rknn.py](../tools/setup_rknn.py)；训练保存时的自动转换由现有保存流程调用。

被动足的专项 CPU 回归可运行：

```bash
PYTHONPATH=source/whole_body_tracking \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest -q \
  tests/test_supermimic_passive_feet.py \
  tests/test_supermimic_gmt_task_config.py \
  tests/test_supermimic_recovery_integration.py \
  tests/test_supermimic_passive_export.py
```

这些测试覆盖 FK 与 MuJoCo 的姿态／速度一致性、原生弹簧、主动／被动维度区分、参考补零、任务隔离、学习更新和 ONNX 数值一致性。它们不等同于实际接触场景中的长期训练收敛或真机验证。

## 13. 修改被动足时应该改哪里

- **弹簧、几何、质量、硬限位**：修改 [MJCF](../source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive/mjcf/a3u_29dof.xml) 并同步 USD；核对 `Physics=mujoco` variant。
- **被动关节名称、排序、actuator 属性**：修改 [a3u_passive.py](../source/whole_body_tracking/whole_body_tracking/robots/a3u_passive.py)。不要把四个关节加进主动动作列表。
- **步长、decimation、任务选择**：共同物理预设见 [presets.py](../source/whole_body_tracking/whole_body_tracking/tasks/tracking/presets.py)，任务步长见 A3U 与 SuperMimic 环境配置，保持控制周期与预处理一致。
- **状态维度、Actor 观测、Critic 特征**：查看 [gmt_state.py](../source/whole_body_tracking/whole_body_tracking/supermimic/gmt_state.py)。改变 Actor 观测意味着还需要修改导出和部署协议。
- **FK 与倒地初始化的最低碰撞点**：查看 [passive_kinematics.py](../source/whole_body_tracking/whole_body_tracking/supermimic/passive_kinematics.py)。mesh 包围盒最低点用于保守摆放，不是完整的动态穿透检测。
- **普通参考初始化及数值防护**：查看 [passive_mdp.py](../source/whole_body_tracking/whole_body_tracking/tasks/supermimic/passive_mdp.py)。恢复任务的额外行为在 [recovery_mdp.py](../source/whole_body_tracking/whole_body_tracking/tasks/supermimic/recovery_mdp.py)。
- **动力学随机化与条件编码**：查看 [gmt_mdp.py](../source/whole_body_tracking/whole_body_tracking/tasks/supermimic/gmt_mdp.py) 和 [gmt_randomization.py](../source/whole_body_tracking/whole_body_tracking/supermimic/gmt_randomization.py)。

相关任务的完整训练、日志和协议说明见 [A3U SuperMimic GMT 任务](a3u_supermimic_gmt.md)。

## 14. USD 物理材质绑定修复

2026-10-30 修复了 `instances.usda` 中越过 reference 子树的物理材质路径。
共享网格实例内不再引用机器人根层的材质，改为在完整机器人 `Geometry` 层绑定
`Physics/PhysicsMaterial`，由碰撞网格继承；原有碰撞形状的显式绑定继续生效。
这样机器人引用到 `/World/envs/env_0/Robot` 后，三个 Physics variant 的全部
66 个碰撞形状都能解析材质，不再出现 `outside the scope of the reference` 警告。

`python scripts/validate_a3u_asset.py` 现在同时检查材质关系、重定位后的目标路径、
碰撞形状的实际材质以及原有的 33 个关节和弹簧参数。检查在内存 stage 中完成，
不会修改资产的 variant selection。

本次没有修改 MJCF、几何或弹簧参数。使用当前 Newton 导入器和原生 MuJoCo
后端对照，修复前后模型的 482 个数值数组完全一致。资产文件的 SHA-256
仍然改变，因此 [asset_compat.py](../source/whole_body_tracking/whole_body_tracking/supermimic/asset_compat.py)
仅放行这一对经过验证的新旧指纹，用于已有被动足 checkpoint 的恢复、播放和
full/split ONNX 导出。其他资产指纹及观测、动力学参数差异仍严格校验。
正在运行的进程不需要重启；新启动的进程会读取修复后的 USD。
