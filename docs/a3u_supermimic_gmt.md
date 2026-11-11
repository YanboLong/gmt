# A3U SuperMimic GMT 协议任务

被动足的机械结构、弹簧参数、PD 与原生阻尼区别、训练状态及部署影响，见 [A3U 被动足结构与 SuperMimic 实现说明](a3u_passive_feet.md)。

GMT 协议现有三个任务：

- `Tracking-Flat-A3U-SuperMimic-gmt-v0`
- `Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0`
- `Tracking-Terrain-A3U-SuperMimic-gmt-v0`

普通 Flat-GMT 是跟踪任务，保留被动足和数值防护；跌倒起身训练独立放在 `fall-recovery` 任务。两者的任务 ID、agent 配置、日志目录和 checkpoint contract 独立，不能互相作为严格 resume。

原来的两个 `SuperMimic-v0` 任务继续保留原观测、连续编码、pelvis 跟踪；被动足、1 ms 积分和 MuJoCo 接触配置与 GMT 任务共用。新任务使用独立配置，不兼容旧任务 checkpoint；恢复时严格验证任务、观测、随机化、物理、数据及网络配置。

## 观测与控制

新任务对齐本地 `supermimic` 参考仓库的 A3 协议：

- 单帧本体 93 维：绝对关节角 29、关节速度乘 0.05 后 29、投影重力 3、pelvis 机体系角速度 3、上一动作 29。
- 历史 10 帧，按从旧到新排列，共 930 维。
- 运动命令 640 维：当前帧及后续 9 帧，每帧关节角 29、关节速度 29、相对当前机器人 torso 的参考 torso 朝向 6D。
- 6D 朝向采用旋转矩阵前两列逐行交错展开 `[R00,R01,R10,R11,R20,R21]`。
- 运动 token 40 维，FSQ 两个 20 维 token，每维 9 级。实现与参考库前向及直通梯度一致；导出包含量化运算。
- 地形任务保持独立 32 维深度 token，decoder 输入为 `40 + 930 + 32 = 1002`。平地 decoder 输入为 970。

物理根状态仍是 pelvis link。跟踪奖励、终止、Critic 跟踪误差使用 `torso_Link`。保留原 `motion_global_root_*` 日志标签，其在新任务中的语义是 torso 跟踪；contract 的 `tracking_anchor` 明确记录此事。D415 继续使用真实 torso 安装外参，深度预处理和短时里程计保持原定义。

Actor 不接收动力学真值；地形 Actor 只读取相机派生的地图。世界模型和 Critic 接收动力学参数，地形版本另外接收仿真地形。地形 Actor 保持原始动作参考，奖励、重置和 Critic 使用经过地形适配的参考，并重新通过 FK 计算 torso 目标。

## 域随机化和推力

环境条件按顺序为：接触摩擦 1、主动关节目标零偏 29、torso COM 偏移 3、具名连杆的 log 质量比、全部模拟关节的 log armature 比、全部模拟关节的 log 摩擦比。三个 GMT 任务均使用 34 个连杆、33 个模拟关节，共 133 维。

- 接触摩擦 0.3–1.2。
- 目标零偏每次 episode 重采样 ±0.01 rad。
- torso COM 偏移 ±[0.025,0.05,0.05] m。
- 普通连杆质量 ×[0.9,1.1]，torso ×[0.8,1.3]，腕部质量增加 [−0.2,2] kg，最低 0.05 kg；惯量张量同比缩放。
- 普通关节 armature ×[0.9,1.1]，踝 pitch/roll 和腰 pitch/roll ×[0.8,1.2]。
- 干摩擦及非零黏性摩擦 ×[1,3]。

除零偏外在启动时采样，并校验物理属性读回值。只随机化已编码的具名连杆。静态条件按环境保存，replay 每步只保存变化的 29 维零偏；取样时恢复完整环境条件，避免重复存储静态参数。

每 3–5 秒在 Actor 输出动作之后、物理积分之前施加世界系速度增量：线速度 ±[0.5,0.5,0.2] m/s，角速度 ±[0.52,0.52,0.78] rad/s。Replay 保存实际 kick 和应用前的倒计时。世界模型训练和 normalization 先加 kick，再预测运动；想象从真实剩余倒计时开始，使用同一采样函数。play/evaluation 关闭上述随机化和推力。

配置可通过 `env.gmt_dynamics`、`env.dynamics_randomization`、`env.push_enabled`、`env.push_interval_s`、`env.push_velocity` 修改。完整范围和时序保存进 checkpoint contract；改动后不能静默 resume。

## 物理和训练

三个 GMT 任务开启 `use_mujoco_contacts=True`，控制周期均为 20 ms，内部 `num_substeps=1`，不使用 Newton 的 `collision_cfg`。三个任务统一使用参考仓库 `6a9ba33` 的被动足资产，每周期二十个 1 ms 步、`njmax=1024`，用于轻质被动足的稳定积分；这会增加物理计算量，不能套用下方旧模型的吞吐数据。

MuJoCo 会将普通 mesh 碰撞体作为凸包处理，不能直接使用整块凹形楼梯 mesh。新地形任务从实际生成的 mesh 提取水平踏面，并合并成精确的 BOX 碰撞体，保留台阶立面和倒金字塔坑底。原 mesh 继续用于深度射线、地形真值和渲染，其碰撞关闭。四类地形的踏面和立面已通过原生 MuJoCo 射线验证，误差小于 `1e-7 m`；默认 4×4 地形使用 1590 个 BOX。未知地形形状会报错，避免静默产生近似碰撞面。

保留 GMT 的片尾最少剩余时长限制、同 bin 回报聚合、每轮标准日志、TensorBoard、100 条动作排名和持续刷新的 `motion_stats.csv`。

平地默认前 500 轮只更新世界模型，之后世界模型与策略共同更新。地形默认 `world_only_iterations=0`，从开始就共同更新，无独立教师训练或冻结世界模型阶段。两者都先填充 replay。

五个 SuperMimic 任务共享 `replay_device=gpu`、`compile_kernels=true`、`amp_dtype=bf16` 默认值，启动时无需重复指定。可用 `agent.compile_kernels=false agent.amp_dtype=none` 显式关闭编译和 BF16；几何计算及 CPU 执行保持 FP32，PPO 配置不变。

编译覆盖世界模型多步损失、想象单步、奖励、Actor/Critic 命令与特征，以及采集时的 Actor、终端 bootstrap、Critic 前向和损失、归一化更新、continuation、折扣目标、lambda-return 和历史观测。地形任务另外编译感知 CNN 前向/损失、地形特征查询及基于足部 FK 的短时里程计。所有这些入口使用 `fullgraph=True`，若发生图断裂会报错；网络对象本身不包装，checkpoint 键和导出格式保持不变。BF16 仍只用于 CUDA MLP；感知 CNN、高度回归、几何及归一化统计保持 FP32。

Critic 批量 FK 的 Inductor 编译单独设置 `max_fusion_size=16`，限制关节链合并成单个内核的规模。原默认融合在 RTX 4090、32768 状态批次上产生每线程 9856 字节的局部内存需求；独立调用时设备显存减少约 2.20 GiB，其中 PyTorch 缓存只增加约 0.30 GiB。限制融合后同规模调用设备显存减少约 0.29 GiB，并通过 eager 数值对照。该额外开销属于 CUDA 内核的寄存器溢出，不计入 `gpu_allocated_gib`。编译、BF16、网络规模和采样批量均保留。新任务的静态域参数按环境保存，避免把不随时间变化的动力学条件复制到 replay 的每一步。

三个 GMT 任务还复用 MuJoCo-Warp 凸碰撞临时空间：3.11 的非 heightfield 内核原本就按固定线程网格、grid-stride 循环依次处理候选碰撞，GMT 将 EPA 和 multicontact 工作区改成每个线程一行，由该线程依次复用。保持上游线程网格选择规则、候选/接触容量、溢出检查、GJK/EPA 迭代次数和求解算法；不是降低接触精度或减少碰撞对。原生 heightfield 自动回到上游完整实现，GMT 的 BOX 楼梯可以使用此优化。实现及 Apache-2.0 许可位于本仓库，不修改环境内已安装的 MuJoCo-Warp 文件；升级该依赖时需要重新运行接触数值对照测试。

GMT replay 的 `action` 是已保存的 pre-reset `next_state[..., physical_dim:]` 的视图（29 模拟关节时 physical_dim=71，Flat-GMT 被动足模型为 79），取样后也复用该字段。追加时校验两个值完全一致，保留 terminal transition 和环形覆盖语义。4096 环境、1000 步、FP32 下减少 453.125 MiB，不压缩数值、不把 replay 或动作数据迁移到 CPU，也不改变训练 batch 或网络。

仍使用原执行方式的部分包括 replay 的变长有效样本选择和校验、优化器/梯度裁剪、统计输出、推力随机调度、传感器更新、仿真器调用及地形参考 IK 调度。相机更新涉及动态有效环境索引；地形适配有全平地分支和分块 IK，未强行包进单个大型 Torch 图。仿真和射线本身使用 Newton/Warp 的内核。低频预测诊断也保留 eager。首次执行不同形状或首次进入策略阶段时需要编译；新增入口会增加首次启动等待，不能用这一轮耗时估计稳定吞吐。已运行的训练进程不会因源码默认值修改自动切换，需重启或恢复后生效。

## Flat-GMT 同步 536f18d / 6a9ba33（2026-10-28）

普通 `Tracking-Flat-A3U-SuperMimic-gmt-v0` 同步被动足和数值防护。恢复逻辑独立放入新增 `Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0`。原有的两个 `SuperMimic-v0` 和 Terrain-GMT 保留其模型、物理步长与 reset 行为。

`536f18d` 的跌倒恢复只由新增 `fall-recovery` 任务启用：训练时每次 reset 有 15% 概率从随机侧躺/俯仰倒地姿态开始，倾角 75–105°，关节在硬限位内采样，速度清零。根据完整碰撞几何的最低点放置到平地上方 1 cm；mesh 用包围盒保守近似。参考持续向前推进，选择起点时尽量留出 150 步（3 秒），不延长短动作，不破坏 GMT 原片尾过滤。

恢复 episode 前 150 步不因高度/倾斜提前终止，片尾、超时和非有限物理状态仍可结束。之后以绝对 torso 高度低于默认站姿高度的 60%，或 torso 竖直分量小于 0.7 判定跌倒。恢复标志整条 episode 保留，站起后不清除。

当 torso 相对参考高度差小于 0.2 m，且投影重力差的二范数小于 0.35 时，使用完整跟踪奖励；否则四项 body 正奖励为零，anchor 正奖励改为 `dt * [0.5 exp(-dz²/0.6²) + 0.25(1+g·g_ref)]`。action-rate 和 joint-limit 惩罚始终保留。这是逐步可逆的奖励切换。Replay 保存 `recovering` 和步前 `episode_step`，想象采用相同门控和 3 秒宽限。没有给 actor/critic 新增恢复标志输入，也没有新增或改变世界模型预热阶段。

`6a9ba33` 增加左右前掌、脚趾四个被动关节。主动动作仍 29，仿真 q/dq 各 33，状态（含上一动作）从 100 变为 108；世界模型输入从 221 变为 241、输出从 70 变为 78，critic 输入从 1002 变为 1022。Actor 的 93×10 本体历史、640 命令、40 FSQ token 和 29 输出不变，运动文件仍只需主动 29 关节，参考被动坐标补零。

新资产独立保存在 `source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive/`，USD 选择 `Physics=mujoco`，FK 读取同目录 MJCF。资产内原生前掌弹簧刚度/阻尼为 2396.666 / 1.51683722，脚趾为 27.58407 / 0.0686125693；armature 分别为 1e-4 / 3e-5。GMT 被动关节 PD 设置为零，避免重复叠加资产中的弹簧。参考中 A3 MJCF 仍指向旧 data 路径的问题也没有照搬。

数值防护在两个平地 GMT 任务启用：非有限物理转移立即结束，日志清零，回放保存有限占位并以 `physics_valid=False` 排除世界模型归一化、窗口损失和想象起点。采样归一化回报饱和到 [-3.2,1]，logits 限制到 [-80,80]，清理非法 history 并保护分母。极端回报的优先级会改变；正常范围内保持原 50/40/10 混合和 GMT 同 bin 聚合/短尾修复。这不是对动力学发散根因的替代修复。

普通 Flat-GMT 保留完整跟踪奖励和相对参考的高度/倾斜终止，从第一步生效；使用 `GmtTrackingMath`，不创建 `recovering` / `episode_step` replay 字段，没有恢复宽限和恢复奖励。两个平地任务都保存 `physics_valid` 并过滤数值异常转移。

仅 `fall-recovery` 任务新增 TensorBoard/终端恢复指标，包括恢复样本的 `Metrics/motion/mpjpe_recovery`、已结束恢复 episode 的 `Train/recovery_survival_time`，以及 `Episode_Termination/recovery_height`、`recovery_tilt`。`physics_invalid` 和采样数值修复计数在两个平地任务均可见。恢复 MPJPE 按有效样本数加权，存活时间按已结束恢复 episode 数加权，不把没有样本的一轮写成零。

使用现有训练、日志、完整恢复和 full/split ONNX/RKNN 导出入口。由于物理资产和世界模型维度改变，旧 29 模拟关节 checkpoint **不能恢复训练到新版 Flat-GMT**；旧 PT 仍可以导出原协议 ONNX。新训练 checkpoint 可在同一任务中完整恢复。两个平地任务的普通 play 都保持从参考姿态起步；只有 `fall-recovery` 任务可用 `env.recovery_force=true` 专门验证倒地恢复。普通 Flat-GMT 不提供该恢复选项。

拆分任务之前的同步验证：54 项专项 CPU 回归及 18 个参数化子项通过，覆盖被动足 FK/碰撞净空、域随机化、真实/想象恢复边界、非有限转移过滤、采样、四任务配置隔离，以及新旧 PT 和 full/split ONNX Runtime 数值一致性。RTX 4090 上另通过 1 项真实 CUDA Inductor + BF16 测试：缩小网络和 batch、合成回放、两轮 world/actor/critic 更新，包含宽限边界与 invalid 转移。这不是物理环境训练或收敛测试。RKNN 的既有转换与发布接口回归通过，本次尚未执行真实 RKNN 编译。

任务拆分后的配置与集成测试共 18 项通过，覆盖独立注册、普通/恢复数学选型、replay 与日志字段隔离、checkpoint contract 区分、数值异常过滤和宽限边界。普通 Flat-GMT 另用 33 坐标的 CPU 合成回放执行两轮 world/actor/critic 更新，三个网络均产生有限梯度并更新参数，整个回放不包含恢复标签。恢复奖励和 continuation 的 `fullgraph + aot_eager` 前向、梯度对照仍通过；这些不代表物理训练收敛。

标准训练入口已尝试 8 环境、2 轮短测，但 `gmt_newton` 在导入阶段要求确认 Omniverse EULA，未进入物理环境。未接受该许可。任务拆分仅进行 CPU 配置、回放、日志、数学和导出验证，不启动 GPU/Kit，也不接受许可；完整物理短测、标准 checkpoint 保存/恢复及播放仍未完成。日志保存在 `tmp/flat_gmt_commit_sync/`，其中 `final_regressions.log` 与 `cuda_learner.log` 为通过结果，`eager.log` 是许可提示，不能当作训练成功日志。

## 命令

在已经安装 GMT 依赖的环境中，从仓库根目录运行。以下是长期训练起始配置，不是吞吐量调优结果；应在 GPU 有足够空闲资源时启动。

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file data/ \
  --num_envs 1024 --max_iterations 320000 \
  --logger tensorboard --viz none
```

跌倒恢复训练使用独立任务：

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0 \
  --motion_file data/ \
  --num_envs 1024 --max_iterations 320000 \
  --logger tensorboard --viz none
```

```bash
python scripts/train.py \
  --task Tracking-Terrain-A3U-SuperMimic-gmt-v0 \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 256 --max_iterations 320000 \
  --logger tensorboard --viz none
```

加 `--check` 可只解析配置。恢复同一任务使用 `--resume --load_run <run目录名> --checkpoint model_XXXXX.pt`，保持其余训练参数一致。世界模型、Actor、Critic、优化器、采样统计和 RNG 会恢复；地形还恢复感知网络及其优化器。仿真和 replay 重新采集，因此不承诺逐位相同的重启轨迹。

标准播放：

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Terrain-A3U-SuperMimic-gmt-v0 \
  --checkpoint /absolute/path/model_1000.pt \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 4 --eval_steps 500 --viz none
```

平地可将 task 换为新平地任务；完整动作评估也支持 `python scripts/supermimic/evaluate.py --checkpoint ... --motion_file ... --viz none`，从 checkpoint 选择新旧平地任务。

## 日志和导出

日志分别位于普通平地 `logs/rsl_rl/a3u_flat_supermimic_gmt/`、跌倒恢复 `logs/rsl_rl/a3u_flat_supermimic_gmt_fall_recovery/` 和地形 `logs/rsl_rl/a3u_depth_supermimic_gmt/`。每次保存 PT 都导出完整及拆分 ONNX/RKNN，每种图仅保留最新文件。平地为 full、motion encoder、decoder；地形另有 depth encoder。导出验证包括 PyTorch/ONNX 和 full/split 一致性。

`dynamics_validation.json` 保存启动时条件范围及物理读回误差，`supermimic_contract.json` 保存观测、随机化和物理约定。RKNN 仍使用仓库现有 `tools/setup_rknn.py` 可重建的转换环境，未引入外部仓库依赖。

新任务在随机化前保存名义物理参数快照，包含默认关节角、Kp/Kd、armature、摩擦、限位及具名连杆的质量、惯量和 COM。训练恢复和播放均校验该快照，防止改了机器人配置却误用相同维度的权重。快照不随随机化或 reset 改变。

新图使用独立 `supermimic_gmt_v1` 协议。此次只接入 GMT 训练、播放、评估和导出；a3_deploy 的旧按键 4 controller 不能直接按旧 `supermimic_v2` 输入解释新权重。导出工具拒绝把新图错误包装成旧 controller 配置；`--onnx_only` 可导出新协议图。

## 本次验证（2026-10-25）

- CPU 回归 215 项通过，另有 4 项名义物理合同专项测试通过；包括固定版本 vibed 的 5 项数值对照。CPU 回归保留 1 项 CUDA 专用测试跳过，另外运行了以下实际 GPU 冒烟测试。
- 新平地和地形任务均使用 4 个环境完成实际 world/actor/critic 更新；最终测试使用默认网络宽度、32 步想象和 BF16，地形同时更新感知网络。为覆盖 push，测试将间隔临时缩短到 0.02–0.04 s，正式默认仍为 3–5 s。
- 地形从 checkpoint 恢复并开启真正 CUDA Inductor 编译与 BF16 后继续更新；首次编译约 336 s，不能计入稳定迭代吞吐。
- 平地 3 种图、地形 4 种图均成功导出 ONNX 和 RKNN，PyTorch/ONNX 及 ONNX full/split 等价性检查通过；未进行 RKNN 板端推理验证。
- 最终地形 checkpoint 通过标准 play 运行 64 步，4 个环境分别覆盖平地、随机台阶、连续楼梯、倒金字塔。相机位置最大几何误差约 `1.91e-6 m`，朝向最大误差约 `2.78e-7 rad`。

这些是通路与数值验证，不是收敛训练。地形权重只更新 2 轮，播放时 4 个结束的 episode 均因跌倒终止；不能据此声称已学会站稳或通过楼梯。正式训练和通过率评估仍需运行长期实验。

最终地形验证产物：`logs/rsl_rl/a3u_depth_supermimic_gmt/2026-10-25_16-53-25_gmt_depth_final/`。最终平地恢复验证产物：`logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-25_16-56-15_gmt_flat_final_resume/`，随后通过标准 play 播放 32 步。CPU 回归明细：`tmp/gmt_final_validation/summary.json`。

默认性能配置及编译覆盖补充验证：四变体均通过 fullgraph/aot_eager 前向、梯度、归一化上限冻结、真实优化、checkpoint 恢复和 ONNX/ORT 对照；另通过深度里程计换帧/reset 与非特权输入隔离测试。未显式传入 compile/BF16 参数的 GPU 冒烟使用 4 环境、缩小网络、8 步想象，各训练 2 轮，并完成全部 full/split ONNX/RKNN 导出。日志为 `logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-25_17-11-46_gmt_compiled_defaults_flat/`、`logs/rsl_rl/a3u_depth_supermimic_gmt/2026-10-25_17-18-56_gmt_compiled_defaults_depth/`；小规模测试耗时不代表正式训练吞吐。

Critic 融合显存修复另做了完整规模平地测试：RTX 4090、4096 环境、`data/lafan1/`、默认网络、4096 个想象起点、32 步 horizon、GPU replay、Inductor 和 BF16。仅设置 `world_only_iterations=0` 以直接检查策略阶段，运行 3 轮；World Model、Actor、Critic 均成功更新。首轮含编译 146.79 秒，后两轮分别 0.553、0.461 秒，PyTorch 张量峰值 14.24 GiB（不含驱动和缓存的全部占用），并非长期吞吐或收敛验证。日志为 `logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-25_17-48-40_gmt_4096_critic_memory_fix/`。


## 全量数据显存验证（2026-10-26）

本次 OOM 的主要额外开销来自 MuJoCo-Warp 凸碰撞工作区。4096 环境下，其按 `naccdmax=300×4096` 分配 EPA 临时数组，物理 CUDA Graph 驻留达到 5.875 GiB，不计入 PyTorch 的 `gpu_allocated_gib`。全量 3783 个动作又比 40 个 LAFAN 动作增加约 1.71 GiB 常驻张量，导致策略阶段内存峰值超过 RTX 4090 容量。此次未修改奖励融合、模型宽度、训练 batch、数据精度或接触容量。

- 工作区按线程复用后，4096 环境的 CUDA Graph 实测 0.78125 GiB，减少 5.09375 GiB；动作字段去重另外减少 0.4425 GiB，合计约 5.54 GiB。
- 全量 3783 个动作、4096 环境、1000 步 GPU replay、4096 想象起点、32 步 horizon、世界模型 batch 2048、每轮 10 次 world update、默认网络、Inductor 和 BF16，通过 40 轮标准训练及 full/split ONNX/RKNN 导出。另运行 60 轮显存/吞吐测量，全部完成；第 21–60 轮平均 0.515 秒、中位数 0.494 秒，Torch 张量峰值 15.503 GiB，结束时设备空闲约 2.19 GiB（桌面也使用同一 GPU）。仅将 `world_only_iterations=0` 用于直接检查策略阶段，正式预热默认值不变。
- 优化前 4096 环境的 LAFAN 基线仍在第 3 轮 OOM，不能用于可靠速度比较。故另做同模型、同数据、同 seed、同超参数的 2048 环境 A/B；两边各运行 60 轮，比较第 21–60 轮。优化前平均 0.481 秒、中位数 0.478 秒；优化后平均 0.471 秒、中位数 0.477 秒。本次对照未见迭代速度下降，不代表所有硬件/动作分布上的固定加速比例。
- 6 项 CUDA 测试通过，覆盖多于线程数的碰撞候选、BOX/MESH 接触、multiccd 开关、CCD 容量溢出、heightfield 回退、求解异常后恢复上游函数；接触位置/深度/法线通过上游数值对照。Replay 和四任务配置回归 8 项、16 子项通过。
- 地形 GMT 任务以 4 环境、缩小网络、8 步想象完成 2 轮 world/actor/critic/感知更新，保持 Inductor 和 BF16；full、motion encoder、depth encoder、decoder 的 ONNX/RKNN 导出通过。此项用于通路验证，不用于推断正式地形训练吞吐。

用户同期修改了默认机器人资产；本次对照显式传入 `env.scene.robot.spawn.usd_path=.../assets/a3_ultra_description/usd/a3u_29dof.usd` 使用原模型，保留新的默认资产配置。上述显存及速度数据只适用于这次原模型测试。长程训练收敛及全量 4096 环境地形吞吐未在本次验证。

验证日志（均为仓库根目录下相对路径）：

- 标准全量训练及导出：`logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-26_00-15-03_full_data_memory_optimized/`
- 全量显存测量：`logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-26_00-24-46_memory_optimized_full4096/`；`memory_profile.json` 记录 CUDA Graph、Torch 和设备内存，`metrics.csv` 记录逐轮时间。
- 优化前对照：`logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-26_00-21-15_memory_baseline_lafan2048/`
- 优化后对照：`logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-26_00-23-06_memory_optimized_lafan2048/`
- 地形通路验证：`logs/rsl_rl/a3u_depth_supermimic_gmt/2026-10-26_00-28-30_memory_ccd_terrain_smoke/`

速度对照只在临时测量入口中恢复旧工作区及旧 replay 存储，并跳过结束后的模型导出；训练循环、日志、优化器仍使用仓库原 runner。正式任务始终使用 `python scripts/train.py`，无需增加启动选项。
