# A3U SuperMimic 代码复现

> 2026-10-29 更新：当前 A3U 任务已统一为被动足模型，33 个仿真关节、29 个策略动作，1 ms 物理步长 / 20 ms 控制周期。原策略输入和编码协议保留，世界模型扩展至 33 关节。旧 29 关节 checkpoint 可按原协议导出，但不能直接完整续训。地形参考和碰撞也使用新足部几何。详见 [被动足说明](a3u_passive_feet.md)。


深度相机与地形任务另见 [A3U 单阶段深度与地形 SuperMimic](a3u_supermimic_depth.md)。

## Flat GMT 的四项 SONIC 奖励（2026-10-31）

`Tracking-Flat-A3U-SuperMimic-gmt-v0` 默认启用 `env.sonic_rewards=true`，在原有八项上增加：

- `tracking_vr_5point_local`：权重 `3.0`，位置误差尺度 `0.1 m`。沿用 SONIC 035 的名字与实际配置：
  **三个点**，分别是 torso 上偏移 `[0.0507937, 0.00056856, 0.55502408] m` 的头部点、左右腕原点。
  各自在机器人/参考的 **pelvis 完整姿态局部坐标系**中比较；原有全局跟踪锚点仍是 torso。
- `anti_shake_ang_vel`：权重 `-0.005`，对 torso、左右腕的角速度模长超过 `1.5 rad/s` 的部分平方后取平均。
- `motor_tn_serial`：权重 `-1.0`，按关节名映射 23 个串联电机的转矩–转速包络。
- `motor_tn_parallel`：权重 `-1.0`，分别通过左右踝、腰部的双线性 Jacobian 查表，将六个关节的
  速度/转矩变换到六个并联电机，计算同样的包络惩罚。

电机项使用 SONIC 035 选用的 `reward_024` 保守 T–N 曲线，软惩罚系数 `0.05`、指数 `8`，
超限惩罚系数 `5`、指数 `2`，利用率上限 `2`。这只限制惩罚函数的幅值，不裁剪执行动作。
四个被动足关节不参与电机惩罚。Jacobian、曲线和上游许可证均随 GMT 打包，运行不依赖 `sonic_for_a3` 仓库。

真实采样和世界模型想象共用一份可微奖励函数；所有权重仅乘一次控制周期 `0.02 s`。
为了使想象状态也能计算电机奖励，两条路径都用控制步末状态重建未限幅的 PD 请求：
`tau = kp * (default_q + calibration + action_scale * action - q) - kd * dq`。
`kp/kd/action_scale` 从实际环境读取，包含每个 episode 的标定偏移。
这与 SONIC 直接读取最后物理子步的 `computed_torque` 有一个采样时刻差异；不是逐子步真实转矩积分。
电机映射和惩罚公式则与上游一致。

终端、CSV、TensorBoard 同时记录四项真实 episode 回报和想象奖励。
正奖励理论上限由每步 `0.10` 改为 `0.16`，episode、完整动作评估、重采样回报的归一化分母同步更新。
因此新旧训练的原始总 reward 不宜直接比较。采样比例、片尾修复、actor 输入输出和部署协议保留。

此默认开关仅作用于普通 flat GMT；terrain GMT、fall-recovery 和非 GMT 任务保留原有奖励。
checkpoint 保存奖励版本、参数和资产哈希，完整续训会检查一致性；旧八项奖励 checkpoint 不能直接作为
十二项奖励训练的完整恢复点。旧权重仍可导出和播放，play/evaluate 默认恢复其原有奖励集。
需要按旧奖励完整续训时显式设置 `env.sonic_rewards=false`。

新增任务：`Tracking-Flat-A3U-SuperMimic-v0`。

这是依据 [SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/pdf/2610.28480)
实现的 A3U 全参考动作跟踪任务。实现覆盖论文主方法的采集、世界模型拟合、可微策略优化和 critic
更新闭环。统一使用 `scripts/train.py --task ...`，由公共训练入口选择 SuperMimic 或 PPO runner，
共享启动、配置保存与日志目录规则。**目前尚未证明改进后策略收敛或部署跟踪成功**。
训练证据与参考仓库的差异见下文，不能将 CPU 测试通过等同于实验复现成功。

本次 v2 改进参考了第三方实现 [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9)
（比对版本 `a1508d42c9d1699a52e8233ab16d08c488441ab9`），采用紧凑状态 + FK、参考动作独立编码、
运行统计归一化、世界模型预热和解析软终止等设计。该仓库是实现参考，不视为论文作者代码或实验结果的独立证明。
本地继续使用 GMT 的 A3U 资产、命名数据映射和 Gym task。

## 当前算法：以 supermimic_vibed 为基准对齐（revision 4，2026-10-24）

基准为 [supermimic_vibed@a1508d42](https://github.com/zita-ch/supermimic_vibed/tree/a1508d42c9d1699a52e8233ab16d08c488441ab9)。
此前 revision 2/3 只参考了该仓库的部分设计，**没有完整对齐算法**；revision 3 又混入了
retargeted 的积分残差、固定误差尺度、干净动作历史和按 horizon 缩放目标。这些不能作为
“vibed 算法在 A3U 上已经复现”的证据。本节替代下方历史记录中的当前实现、默认预算及归因结论。

### 片尾重置采样修正（2026-10-24）

33000 轮 checkpoint 的 52,506 个起点 bin 中，bin 8098 对应一个 203 帧动作的
第 200～201 帧，只剩 1～2 个可执行转移，但低回报 softmax 及历史权重让其采样概率达到
约 50%。按该 checkpoint 的分布固定随机种子抽取 200,000 个起点，其中 50.455% 只剩
不超过 2 步。这会产生大量快速结束的 episode，压低按已结束 episode 统计的平均长度，
也使这些转移无法作为完整 H=32 步想象轨迹的起点。

当前默认 `env.commands.motion.reset_min_remaining_s=1.0`：在 50Hz 下，重置起点至少
留出 50 个真实参考转移。起点范围为 `0 <= start <= L-1-min(50,L-1)`。
50/40/10 的采样混合只在有合法起点的 bin 上归一化，bin 内直接对合法区间均匀采样；
不先采片尾再裁剪到某一帧，避免制造新的概率堆积。不到 1 秒的动作从第 0 帧开始，
保留其完整可用时长。片尾仍正常终止，剩余参考、奖励、失败判据和第 0 帧完整动作评估均不变。

这是针对当前动作库暴露的问题增加的采样约束，**不是论文或两个参考仓库已有的 1 秒要求**。
vibed 只预留至少 1 步，当前对照版本的 retargeted 只预留至少 2 步，都不足以避免此问题。
如需调整，可在原训练命令末尾添加 `env.commands.motion.reset_min_remaining_s=2.0`；
设为 `0` 可恢复仅预留下一帧的起点范围，用于对照。

可直接恢复现有 revision 4 checkpoint，无需重训网络。保留原始 bin 编号，恢复时屏蔽无效
片尾的当前/历史概率，并仅清空合法起点范围发生变化的 bin 的统计，避免继续使用来自片尾
瞬时奖励的旧标签。其余 bin 的统计、actor/world model/critic 和优化器均按原方式恢复。
新的 sampler checkpoint 会保存最少剩余步数，后续以相同设置恢复不重复清空。

对上述 checkpoint 使用新规则再次抽样 200,000 次，剩余不超过 2 步的比例降为 0；
该动作库只有 3 段短于 1 秒的动作，它们从首帧开始，最短仍有 36 个真实转移。
这是离线采样验证，实际 episode 长度和跟踪质量需在继续训练/完整评估后观察。

该问题还叠加了参考数据异常：`bones-seed/230118/kneeling_start_001__A122_M.npz`
共 203 帧，以训练 URDF 中左右 `knee_Link` 的小腿圆柱碰撞体计算，帧 96～202 至少一侧
穿入 z=0 地面超过 5mm（107 帧，帧号从 0 开始），最深约 8.2cm，最后两帧仍约 7.8cm。
文件的 `min_foot_height` 却始终为正，足底高度正常不能替代全身碰撞质检。
最少剩余时长约束只解决退化的 reset 分布，不能使这条参考在物理上可行；该动作需隔离或
修复重定向后重新验证接触。此次采样修正未修改原始 NPZ，也未自动排除此动作。

新增终端、CSV 和 TensorBoard 指标：

- `Metrics/motion/sampling_short_tail_prob`：当前重置分布下只剩不超过 2 步的概率。
- `Metrics/motion/sampling_remaining_steps_mean`：重置起点到原始片尾的期望剩余步数，
  尚未考虑 10 秒 episode 上限和实际摔倒，不能视为存活时长。
- `Metrics/motion/sampling_eligible_bin_fraction`：仍有合法起点的 bin 占比。

采样熵、已访问比例与回报范围针对合法 bin 计算。`Train/mean_episode_length` 继续如实
统计完整训练 episode，不剔除短 episode 来美化数值；评估重点仍是完整动作完成率和跟踪误差。

### 500 轮预热的确切出处

vibed `train.py:36-37` 默认 `warmup_steps=64`、`wm_only_iters=500`；`train.py:321`
用 `it >= args.wm_only_iters` 启动策略更新。因此先采集 64 个并行仿真步，接着前 500 个
更新轮次只拟合世界模型，第 501 轮开始 actor/critic 更新。它并非先用专家策略采集数据。
论文 Algorithm A.1 写明每轮更新世界模型和策略，正文、该算法和表 A.5 没有列出 500 轮预热；
这里属于参考实现的工程选择，不声称是论文要求。当前保留相同默认值，可显式设为 0 做消融。

### 已修正的训练差异

1. **世界模型。** 恢复直接预测局部状态增量；输入为 71 维不变状态特征、29 维实际执行动作、
   33 维 context，共 133 维。去掉之前额外输入的上一动作。context 按参考的摩擦中心/尺度、
   标定偏差和 COM 尺度归一化。损失使用 `max(output_std, error_floor)`，8 步误差先按状态维度
   平均、再按时间求和和 batch 平均；终端日志单独除以 8。此前的有效时间步平均改变了反传尺度。
2. **Actor 初始化及目标。** 输出层恢复为 PyTorch Linear 默认权重乘 0.01，而非正态标准差
   0.01；默认最后隐藏宽度 256 时，旧初始化的权重标准差约大 27.7 倍。恢复
   `loss=-mean(J)`，不再除以 horizon；保留相同 Adam betas、范数及逐元素裁剪顺序。
3. **Critic。** 补上 14 个身体的 42 维位置误差，根位置误差改为 heading 坐标；去掉上一动作。
   输入由旧 901 维变为 914 维。actor 更新后，用全部 H+1 个想象状态更新 critic 归一化，
   再用该归一化计算一次 lambda targets 并固定供所有 critic minibatch 使用。
   此前只用 replay 起点更新 critic 归一化，目标分布不同。
4. **采集及重置。** 噪声在 runner 中加入，执行动作限幅到 ±20；实际执行动作进入上一动作历史、
   action-rate 奖励和 dynamics replay，想象动作仍无探索噪声。移除自定义探索 action term，使用
   GMT 的标准 JointPositionAction。重置位置、旋转向量、根速度和关节角扰动采用 vibed 的范围，
   关节重置裁剪到硬限位；每次 episode 重采样标定偏差。评估仍关闭这些扰动。
5. **起点及采样。** 策略训练只从还剩完整 H 步的 replay 状态起步。return sampler 改为起点 bin
   的折扣回报；正常截断按平均奖励 bootstrap，物理失败不 bootstrap；使用 0.2 return EMA 和
   0.001 历史 softmax EMA，保留 50/40/10 混合。此前是每个访问 bin 的剩余轨迹回报，归一化与更新
   时点均不同。当前 gamma 同时传给 sampler 和 actor/critic。
6. **奖励速度语义。** 当前实际和想象奖励均使用 FK link 原点速度，与 vibed 一致。旧 revision 2/3
   的 COM 速度奖励仍由旧 checkpoint 的 contract 指定，play/evaluate 按该记录恢复，避免历史分数
   被新口径悄悄改写。根位置/姿态奖励始终存在，权重 0.5，全部奖励只乘一次 dt。
7. **训练预算。** vibed 的 320,000 iteration 本身就是更新轮次，学习率衰减 250,000 轮；UTD=0.4
   下分别对应 800,000 / 625,000 个并行环境采集步，不含预填充。此前换成 128,000 / 100,000
   是沿用了 retargeted 的循环口径，不是 vibed 对齐；当前已恢复 320,000 / 250,000。

### 数值对照及保留的边界

`tests/test_supermimic_vibed_parity.py` 直接加载上述提交的原始网络、MDP、旋转和目标编码，
以相同 A3U FK/状态/参考/权重进行对照。通过 AST 只提取 upstream 训练函数，绝不导入其训练入口。
测试覆盖：观测/目标/critic 特征、奖励和软终止、8 步世界模型损失和参数梯度、actor 初始化，
以及直接执行 upstream `policy_update()` 与本地一次完整 actor/critic 更新后的权重、梯度和归一化。
比较容差为 `atol=3e-5, rtol=3e-4`。另有仅保留根位置奖励的 BPTT 测试，确认 actor 获得非零有限梯度。

为兼容现有部署接口，继续使用 xyzw 四元数、按列拼接的 6D 旋转、目标关节角减 default_q。
参考实现的矩阵/6D 展平顺序和目标关节角偏置通过显式置换及归一化均值平移对照，属于等价表示。
保留零旋转处稳定的 atan2 测地角、预 reset 状态采集及重放边界保护。相同 bin 同时结束的多个
episode 先聚合均值再做 EMA，避免 upstream 重复索引赋值的写入次序歧义；不生成只有末帧、
没有可执行转移的 bin。全短动作库/没有有效起点时有明确异常，避免 upstream 无限重采样。

**不能把缺少根位置观测归因为旧模型无法站立。** vibed 的 actor 同样没有显式根位置误差，
但该误差进入解析奖励、critic，并通过可微世界模型影响 actor。奖励不等于为部署增加定位传感器，
二者也不能相互替代；本次首先验证了奖励梯度链路。两个头部关节是否进入策略不构成算法差异。

### retargeted 的 A3 专项内容

可参考的是从 A3 SONIC 参数生成每关节 KP/KD、effort、velocity、armature、default_q 和
`0.25*effort/KP` action scale，以及按名称选择 14 个跟踪刚体。本地已有对应 A3U 资产及映射，
不直接加载其 31 维权重。其数据适配还包括 BVH 坐标约定/骨盆支点、足底网格高度标定、有限位的
腿部接触修正、修正量质检及明确的过滤名单；这些比简单更换描述文件更值得检查。
其 A3 BONES 扩容使用 LAFAN 50% 重放，是数据课程选择，未照搬到缺少该动作组的本地数据。

本轮保持 GMT A3U 的 USD、驱动参数及物理设置。vibed/retargeted 关闭自碰撞，本地仍开启；
接触求解器和物理子步也不同。因此数值对照证明的是同一状态下的训练内核，而非两个仿真环境
逐步等价。retargeted 的额外 `anchor_obs` 和 termination MLP 没有加入当前基线。
这些物理/数据因素应在算法基线建立后单独验证，不能代替对算法差异的检查。

revision 4 的世界模型、critic、归一化和动作历史发生改变，必须重新训练；旧 revision 2/3
checkpoint 的 actor 仍可播放/导出，但禁止作为新训练的完整 resume。恢复 revision 4 时校验
训练配置、动作库以及奖励速度语义。数值对照和短冒烟均不证明策略已收敛或静止保持合格。

本轮验证：83 项测试通过，其中 5 项直接使用上述 vibed 源码；对照参考包含随时间变化的
根位姿/速度、关节角/速度以及窗口末端钳制，避免恒定参考掩盖帧索引错误。修改范围内 Ruff
检查通过。标准 `scripts/train.py` 完成 8 环境的普通 4 轮、编译/BF16 8 轮、从第 8 轮恢复到
第 10 轮三次冒烟；均保留默认网络宽度，只缩小 batch、环境数并将预热缩为 2 轮。
累计 episode 奖励分项和、想象奖励分项和，以及 1190 个 CSV/TensorBoard 值一致。
旧 34k actor 在 8 组输入上的 PyTorch/已部署 ONNX 最大动作差为 `3.34e-6`，加载及推理兼容。
证据保存在
`logs/rsl_rl/a3u_flat_supermimic/2026-10-24_00-15-39_vibed_alignment_resume_smoke/alignment_validation.json`，
同目录有完整测试和 upstream 对照日志；三份运行目录均有 `smoke_console.log`。所有冒烟已退出。

### 策略阶段显存修正（2026-10-24）

`2026-10-24_00-36-08` 使用 4096 环境、完整 `data/`、4096 条想象轨迹、H=32，
未开启编译/BF16。在完成 500 轮世界模型更新后，第一次策略更新于 critic FK 处 OOM。
原因之一是本地此前为全部 H+1 状态构建了带梯度的 critic 特征和网络前向；vibed 仅对末端
bootstrap 保留该梯度，完整 critic 训练特征在 actor backward 后以 `no_grad()` 生成。

当前实现已调整执行顺序，并完成以下内存优化：

- actor 只计算末端 critic；critic 训练特征在 actor 更新后分块生成，限制临时 FK 工作区。
- critic 使用只计算位置的 FK，省去不参与其输入的刚体速度及姿态输出。
- reference-only goal 在 critic 阶段重新计算，未来窗口使用 `unfold` 视图；不在 BPTT 图仍
  存活时额外堆叠完整的 H+1 目标张量。
- 全部转移有效时，critic 训练输入保留视图，避免布尔索引复制整份轨迹特征。

保留 H=32、策略 batch=4096、世界模型 batch=2048、完整网络、奖励、归一化顺序和优化器
语义。revision 4 checkpoint 格式保持兼容。动作库和 ReferenceBank 已共享同一份张量，
当时默认 replay 位于 CPU；这两部分没有额外整份 GPU 副本，因此没有改动共享 GMT 数据加载器。
2026-10-25 起 replay 默认改为训练 GPU，下面的历史显存测量仍对应 CPU replay。

同一 RTX 4090 上，两次独立算法更新的最大 PyTorch allocated 显存由 **18.28 GiB 降至
16.05 GiB**，减少约 2.23 GiB（12.2%）。对照使用相同随机种子、输入、默认网络和 batch，
FP32、无编译；两次 actor/critic loss 一致。该数字不包含仿真及完整动作库。

完整入口测试 `2026-10-24_01-00-05_memory_smoke_fp32` 使用完整 `data/` 的 3780 条动作、
4096 环境和上述默认算法规模；只将预热缩短为 1 轮、总轮数设为 3。两次策略更新均成功，
PyTorch 峰值分配显存 **18.43 GiB**，保存、导出和退出正常。该指标不含 Warp/CUDA 驱动的
非 PyTorch 分配及其他进程，不能视为整卡占用。

相同完整数据及算法规模的 `2026-10-24_01-01-27_memory_smoke_compile_bf16` 开启
`agent.compile_kernels=true agent.amp_dtype=bf16`，完成 4 轮（3 次策略更新），PyTorch 峰值
分配显存 **11.36 GiB**。首次世界模型和策略编译分别包含在约 80 秒、144 秒的首轮耗时中；
后续两轮总迭代时间约 0.73–0.79 秒，仅为短测试观测，不作长期吞吐保证。两组测试均已退出。
因此当前 4096 环境的默认 4096 策略 batch 已经过实际入口验证，无需为绕过本次 OOM
缩到 1024；24GB 卡仍建议开启上述编译/BF16 配置以留出余量。16384 环境没有在本轮验证。

新增位置 FK 数值/梯度等价、critic 图生命周期、分块参考窗口边界测试；连同 upstream 原始
`policy_update()` 对照及公共入口测试共 86 项通过。测试验证内存管理与训练数值，不证明收敛。
数值、源文件校验和、前后独立算法测量及两组完整入口记录保存在
`logs/rsl_rl/a3u_flat_supermimic/2026-10-24_01-00-05_memory_smoke_fp32/memory_validation.json`；
两组运行目录均保存 `smoke_console.log`、TensorBoard、CSV、checkpoint 和导出文件。

## 历史 revision 3：参考 supermimic-retargeted 的改动（2026-10-23）

对照版本：[tianshuwu/supermimic-retargeted@ff69a0e](https://github.com/tianshuwu/supermimic-retargeted/tree/ff69a0e5305126eb5b80b323bcd815805bc3df4e)。
已阅读其 A3 资产构建、世界模型、BPTT、探索动作、日志和数据处理实现。它是个人适配，
核心来自 SuperMimic-Reproduced，不能当作论文作者实现。以下说明针对代码差异，未独立重跑其训练。
后文 v2 的训练日志和实验结果是历史记录；当前启动方式和奖励口径以本节及文末命令为准。

### 两个参考仓库的日志审计与本地补齐（2026-10-23）

核对范围包含两个仓库的训练循环、指标生产函数、环境终止/命令管理器、评估脚本和绘图入口。
不能把“环境中计算了指标”等同于“训练循环已把指标写进 TensorBoard”。

**supermimic_vibed，提交 a1508d4。**
[训练循环](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/supermimic/train.py)
默认每 50 轮写终端和 `train_log.csv`，该训练入口没有 TensorBoard writer。CSV 的全部字段为：
`iteration, wall_h, sim_steps, wm_loss, wm_err8, pi_loss, v_loss, imag_rew, pi_gradnorm,
imag_survival, sim_rew, ep_len, ep_ret_norm, term_frac, it_per_s, lr`。
终端只显示其中一部分，profiling 另打印采集、世界模型、想象前向/反向及 critic 耗时。
`sim_rew` 已除以单步上限 0.1；`ep_ret_norm` 除以实际执行步数乘 0.1；`term_frac` 是失败数/结束数。
它没有 GMT 那种完整 `Metrics/motion/*` 或分原因 `Episode_Termination/*` 训练输出。
[评估入口](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/supermimic/evaluate.py)
独立写 `eval.csv`、每 checkpoint 的 JSON：逐动作归一化回报、动作等权及帧加权汇总、失败数和失败动作名单。
评估的归一化分母是完整动作长度，与训练的实际存活长度归一化不同。绘图脚本读取这两份 CSV，
没有额外生成新的训练指标。

**supermimic-retargeted，提交 ff69a0e。**
[训练循环](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/src/supermimic/training/loop.py)
默认每 50 次环境采集步输出，smoke preset 为 20；TensorBoard 在运行目录的 `tb/`。
实际写入的训练标量包括：

- `wm/`：`loss, state_loss, term_bce, term_acc, nse_1step, nse_kstep, grad_norm`，
  另有额外 replay 前向测得的 `online_nse_1step, online_nse_8step`。
- `policy/`：`imag_objective, imag_return_undisc, imag_reward_mean, imag_survival_H,
  imag_dhat_mean, policy_grad_norm, action_abs_mean, critic_loss, critic_value_mean, critic_target_mean`，
  以及 `imag_r/<八个奖励项>`。
- `train/episode_norm_return, train/episode_len`，`lr`，`time/sim_s_per_iter,
  time/wm_s_per_iter, time/policy_s_per_iter, time/hours, time/updates`，
  `sampler/entropy, sampler/bin_return_mean`。

[命令项](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/src/supermimic/envs/mdp/commands.py)
还计算 anchor/body 位置和旋转误差、关节角/速度误差、采样熵和 episode return-to-go。
但训练循环接收 `extras` 后没有把它整体写给 writer，不能声称上述环境误差或全部终止项已出现在其训练曲线里。
[独立 benchmark](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/src/supermimic/eval/benchmark.py)
记录逐动作帧数、实际步数、失败与失败时刻、回报分项，以及动作等权/步数加权回报、完成比例、
完整动作加权回报。另一个 hand-tracking 评估记录左右掌位置误差、姿态均值/P95、腕关节 MAE、
窗口失败及完成情况。这些是独立评估输出，并非每轮训练日志。

**GMT 本地补齐。** 终端、原生 TensorBoard 和 `metrics.csv` 默认每轮记录同一份数据，使用
GMT 现有任务常见的 `Metrics/motion/*`、`Episode_Termination/*` 命名：

- `Episode_Termination/time_out, clip_end, fallen, root_height, root_tilt, external_reset`：
  前三项直接保存 termination manager 在自动 reset 前的触发标记；height/tilt 是 fallen
  的两个现有判据，external_reset 区分 GUI 等外部 reset。分母为最近 100 个结束 episode，
  与主回报窗口一致；标记可以同时触发，总和不要求为 1。未结束 episode 不计入分母。
  `foot_body_pos` 不是当前终止条件，不伪造该项为 0；超时或到达片尾也不自动等同完整动作评估成功。
- `Metrics/motion/error_anchor_pos, error_anchor_xy, error_anchor_rot, error_anchor_lin_vel,
  error_anchor_ang_vel, error_body_pos, error_body_rot, error_body_pos_global, error_body_rot_global,
  error_body_lin_vel, error_body_ang_vel, error_joint_pos, error_joint_vel, error_joint_pos_rms,
  error_joint_vel_rms, mpjpe`：当前迭代的真实采集帧均值，包括终止帧，排除自动 reset 后的新位姿。
  root 为 pelvis link；body 由实际根/关节状态及随机化 context 做 FK，速度使用 COM 约定。
  长度单位 m、角度 rad、速度 m/s 或 rad/s；关节 `error_joint_*` 是整向量 L2，`*_rms` 是每关节 RMS。
  `mpjpe` 是 14 个跟踪刚体在 pelvis xy/yaw 对齐后的平均位置误差，单位 mm，不是 29 个关节角误差。
- `Metrics/motion/ep_error_anchor_xy, ep_error_anchor_rot, ep_error_body_pos, ep_error_body_rot,
  ep_error_joint_pos_rms`：每个结束 episode 内先按时间平均，再对最近 100 个 episode 等权平均。
  奖励累计、误差平均、结束标记比例各自按其含义统计，不能把终止瞬间误差当整条轨迹误差。
- `Metrics/motion/sampling_entropy, sampling_top1_prob, sampling_top1_bin,
  motion_sampling_prob_entropy, sampling_visited_fraction, sampling_return_mean,
  sampling_return_min, sampling_return_max`：实际 return sampler 的全库一秒 bin 概率，
  不是 PPO tracking-error sampler。熵除以 log(合法 bin 数/动作数)，单类别熵为 0；top1 bin 是
  全局索引除以原始 bin 总数。return 统计只包含访问过的合法 bin，不把初始化占位值当观测；
  尚未访问时不输出。片尾修正后另有剩余参考时长、短片尾概率和合法 bin 比例，见前文。
- `Train/episode_normalized_return` 按论文 §4 / Fig. 4(b,c) 的训练 episode 口径：
  每个 episode 的未折扣累计奖励除以 `0.1 * planned_steps`，再对最近 100 个结束 episode 等权平均。
  `0.1 = dt * (1+1+1+1+0.5+0.5)`；惩罚保留，结果不裁剪到 `[0,1]`。
  `planned_steps` 在 episode 首步、自动重置之前固定，为参考剩余有效步数与时间上限剩余步数的最小值。
  提前跌倒不会缩短分母，未完成部分相当于零奖励。`Train/mean_episode_planned_length` 同时记录这个分母长度。
  例如计划 500 步、100 步跌倒、每步 0.08，归一化回报为 0.16，旧口径为 0.8。
  训练使用随机起点、自适应采样及探索；论文也明确区分训练回报与完整动作 checkpoint 评估。
  完整动作评估仍用 `evaluation.py` 的 `mean_normalized_return`，每个 clip 从首帧执行一次，
  分母固定为 `0.1 * (frames-1)`。训练 episode 失败比例不是论文 Appendix F 的唯一失败动作数。
  主 `Train/mean_reward` 仍是累计回报。
- `WorldModel/online_prediction_nse_1step` 和 `online_prediction_nse_<window>step` 对应论文 Fig. 3(c)
  描述的在线预测测量方式：最新采集的连续轨迹、真实执行动作、从真实起点自回归，只比较物理状态，
  以固定标称尺度归一化后取平方均值。报告第 1 步与第 k 步（默认 8），不是 8 步误差平均。
  终止那一步计入，跨 reset 后的步不计入；无完整窗口时不输出伪造的末步误差。
  每 `agent.world_diagnostic_interval=50` 轮、最多 `agent.world_diagnostic_envs=256` 个环境，
  在本轮世界模型优化前测量；普通训练日志仍每轮输出。设 interval 为 0 可关闭额外诊断。
  这些轨迹来自在线 replay，不宣称独立 held-out 验证集。诊断不消费训练采样随机数。
  **论文没有公布标称尺度数值**，GMT 明确采用 `agent.world_error_scales=(0.05,0.1,0.5,1.0,0.1,2.0)`，
  依次为根部位置 m、旋转 rad、线速度 m/s、角速度 rad/s、关节位置 rad、关节速度 rad/s。
  因此可比较定义和本次训练趋势，不能声称与论文 0.007–0.011 数值直接等价。
- 优化 batch 的一步和末步误差改名为 `WorldModel/train_scaled_mse_1step` 与
  `WorldModel/train_scaled_mse_<window>step`，明确它们按动态 output std/error floor 缩放，
  不再冒充论文的固定标称误差。世界模型和 critic 的主 Loss 日志分别按 Eq. 1 / Eq. 3
  对时间求和、对窗口/rollout 求平均；旧的每步缩放另记 `Loss/world_per_step`、`Loss/critic_per_step`。
  这只调整统计值，保留优化器损失与梯度的现有实现。`Train/imagined_steps` 记录累计想象步数，
  每次 policy 更新增加 `imagination_batch_size * horizon`，不把 critic 重复训练计作新想象数据。
  world/actor/critic 梯度范数和
  `Critic/value_mean, target_mean`、`Imagination/undiscounted_return, continuation_mean` 和
  `Imagination_Reward/<八项>` 补齐想象诊断。想象分项是带 clip mask 的单步均值，不是实际 episode 回报。
  `Train/policy_updates, world_updates, replay_transitions` 与显存、保存耗时写入 TensorBoard/CSV。

本地是解析软终止，没有可训练终止 head，因此不填 `term_bce/term_acc`；没有 PPO 的熵项或
push curriculum，也不填对应假零。固定尺度在线误差与训练 batch 误差分别命名；
独立 benchmark 和推扰评估不伪装成训练指标。每个新训练目录保存 `metrics_protocol.json`，
记录公式、尺度、窗口和统计人群；旧日志不回写，旧 checkpoint 可按现有 resume 流程在新目录继续。
旧 `Tracking/*` 两项保留供已有面板使用。新增诊断不改奖励权重、终止阈值、策略目标或 checkpoint 格式；
当时的 revision 3 checkpoint 可在同版本恢复；当前 revision 4 不兼容其完整训练恢复。

此前诊断链路验证（2026-10-23）：85 项 CPU 测试通过；通过标准 `scripts/train.py` 完成三次 8-env GPU 冒烟测试：
4 轮短 episode（实际记录 time_out）、24 轮编译/BF16 正常时长 episode（实际记录 fallen/root_height），
以及从第 24 轮 checkpoint 恢复到第 26 轮。逐项校验 1432 个 CSV/TensorBoard 诊断值一致、
全部数值有限、实际/想象奖励各分项和等于各自总值、MPJPE 单位换算一致。恢复测试未完成新的
episode 时不伪造 episode 指标。证据见
`logs/rsl_rl/a3u_flat_supermimic/2026-10-23_23-23-51_diagnostics_resume_smoke/logging_validation.json`，
三份运行目录均保留 `smoke_console.log`。这是日志链路验证，不代表策略收敛或部署成功。

### 已融入的改进

1. **世界模型加入速度积分先验。** 原实现直接学习位姿、速度的独立增量；参考实现先更新速度，
   再积分位置、姿态和关节角，网络预测剩余修正量。GMT 现在采用后者，并将世界模型输出归一化
   的监督对象同步改成积分残差。零残差初始化保持匀速运动；测试覆盖旋转、平移、关节速度和
   非零目标的精确重建。这能减少网络重新学习基本运动学的负担，但不保证消除长时预测误差。
   [参考 state_spec.py](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/src/supermimic/world_model/state_spec.py)

2. **世界模型误差使用固定物理尺度。** 原实现以近期状态增量的标准差归一化监督误差，动作库、
   策略阶段和探索幅度变化会同时改变损失权重。现在采用参考实现的六类尺度：根位置 0.05 m、
   根旋转 0.1 rad、根线速度 0.5 m/s、根角速度 1 rad/s、关节角 0.1 rad、关节速度 2 rad/s。
   输入/输出的运行归一化仍保留；损失尺度与它们分离。两边仍有结构差异：本地保留 LayerNorm、
   reset mask 和对有效时间步/维度的平均，不声称与参考实现的梯度完全等价。

3. **区分策略动作和执行噪声。** 原采集将 `a + noise` 同时作为下一步历史和动作变化惩罚的输入，
   而想象 rollout 用的是干净动作。现在探索噪声只在 action term 计算实际 PD 目标时加入；
   actor 的上一动作和 action-rate 惩罚使用干净动作，replay 的 dynamics action 使用实际执行动作。
   replay 保留 next_state 中独立的干净动作，不能再用执行动作重建它。自动 reset 后两类动作都清零。
   [参考 actions.py](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/src/supermimic/envs/actions.py)

4. **BPTT actor loss 除以 horizon。** 与参考 `loss = -J / horizon` 一致，降低反传原始梯度尺度对
   预测长度的依赖；critic 的 lambda-return 继续使用原始回报单位。Adam 和裁剪意味着实际参数更新
   量并非机械地缩小 32 倍。真实终止/clip 边界仍阻断回报，不能奖励重复钳制在动作末帧的虚假未来。
   [参考 policy_trainer.py](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/src/supermimic/imagination/policy_trainer.py)

5. **直接使用 GMT 公共训练流程和 TensorBoard。** 删除独立的 `scripts/supermimic/train.py`。
   所有训练经过现有 `scripts/rsl_rl/train.py` 的配置解析、launcher、目录创建、机器人参数记录和
   `params/env.yaml`、`params/agent.yaml` 保存；只有 runner 按 task 切换。使用现有
   `--logger`、`--experiment_name`、`--run_name`、`--resume`、`--load_run`、`--checkpoint`。
   默认输出 `logs/rsl_rl/a3u_flat_supermimic/<时间戳>[_run_name]/`，训练进程直接写 events，
   无需 converter、watcher 或 experiment supervisor。

6. **累计回报和跟踪误差分别记录。** `Train/mean_reward` 是最近 100 条已结束 episode 的
   **未折扣奖励总和的均值**，包含终止帧，跨采集批次累计；没有 episode 结束时不伪造零值。
   `Train/mean_episode_length` 对应同一窗口。`Train/mean_step_reward` 才是单步均值；
   `Episode_Reward/*` 是各分项的累计 episode 回报均值，求和应等于主回报。
   另外记录真实采集的根位置误差（m）、关节 RMSE（rad）、episode 失败率，以及 world/actor/critic loss、
   想象存活率、梯度范数和 FPS。原 reward 权重与 dt 没有为了放大曲线而改变。

7. **对齐训练预算的计数单位。** 参考仓库的 320,000 iterations 是并行环境步，而 GMT 的
   iterations 是优化轮次。在 UTD=0.4 下，当前默认总目标改为 128,000 次更新，学习率衰减到
   最终值的时点改为 100,000 次更新，分别对应 320,000 / 250,000 个采集步（不含 replay 预填充）。
   原来将这两个环境步数字直接作为更新次数，使训练预算和衰减周期扩大了 2.5 倍。

训练 episode 会从参考动作的随机帧开始，最多 10 秒，遇到失败或 clip 结束会提前终止。
因此上述累计回报是完整的**训练 episode**，不是保证从原始动作首帧到末帧的评估。单步理论上限
仍为 `5 × 0.02 = 0.1`，500 步 episode 的理论上限为 50；短 episode 的累计回报相应更低。
奖励项与动作分布不同，数值仍不能直接等同于 SONIC 的效果。完整动作评估继续用现有 evaluate 入口，
按原始完整轨迹长度归一化并惩罚提前失败。

### 参考结果更好的其他原因及本次边界

- **额外根位姿观测是实验条件差异，未证明是失败原因。** 参考仓库公开 A3 实验使用 `anchor_obs`，向 actor 提供仿真真值
  算出的参考/机器人锚点相对位置和姿态。本地 actor 有参考相对姿态，但没有根位置误差，不能直接
  观测全局平移漂移。直接加入这项会要求部署端提供匹配的定位估计，不能把它悄悄当作纯 IMU/编码器
  策略。因此本次保留 99×10 历史、730 维参考和 29 维动作接口，用真实根误差曲线暴露这一限制。
- **数据与本体并不相同。** 参考使用 31 关节 A3、SOMA 重定向、LAFAN 骨盆支点修正和足底接触质检，
  并关闭自碰撞。本地是 29 关节 A3U、已有 BONES NPZ 和 GMT 物理资产，保留自碰撞；没有混用 A3
  权重、关节顺序或过滤其不同数据集的名单。参考的 40 条 LAFAN 零失败是其公开实验记录，不是本地验收。
- **扩容时的旧动作重放有价值，但需对应数据。** 参考 A3 扩容 BONES 后用 50% reset 概率保留 LAFAN。
  本地当前训练目录没有对应的 40 条 LAFAN 课程，不凭空套用该名单或概率。未来加入分组课程应在固定
  留出动作集上比较，避免只看训练回报选模。
- **保留已知阈值的解析软终止。** 参考训练一个 termination MLP，本地高度/倾斜判据已明确，继续
  使用同一判据的可微近似，保留 reset-safe replay 和独立 FK 数值验证。没有证据表明仅换成学习头
  就能修复当前问题，因此不同时引入这一额外不确定性。
- 参考 A3 的 actuator **也显式设置了 armature**，不能用其效果证明 armature 无关；本次没有修改
  A3U 的 MJCF、armature、KP/KD 或 action scale。
  [实验条件](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/docs/EXPERIMENTS.md)
  · [资产配置](https://github.com/tianshuwu/supermimic-retargeted/blob/ff69a0e5305126eb5b80b323bcd815805bc3df4e/src/supermimic/robots/assets.py)

该历史版本训练算法标记为 `algorithm_revision=3`。旧 v2 actor 仍可由已有播放/导出工具读取，但其世界模型
和动作历史训练语义不同，公共训练入口拒绝将旧 checkpoint 作为新算法的完整 resume。正式改进实验
应从头训练；新版本 checkpoint 可以用公共 resume 参数继续，需保持动作库和训练超参数一致。

### 本次验证

- CPU 全部 82 项测试通过：速度积分与残差重建、固定误差尺度、BPTT/编译等价性、干净/执行动作
  分离、末状态/reset 边界、累计 episode 回报、TensorBoard tags、通用入口及原有 GMT 回归。
- GPU 小网络冒烟：8 个环境、6 次更新，覆盖 world warmup、actor/critic、保存和导出。
- GPU 正式网络宽度冒烟：32 个环境、batch=64、8 步 world window、32 步 BPTT、BF16 + Inductor，
  完成 2 次更新。actor 权重在策略更新后实际改变，最大变化约 `2.0e-4`。
- 使用标准 `--resume --load_run --checkpoint` 从第 2 次继续到第 3 次更新；新 run 的 TensorBoard
  从 step=3 记录。检查点恢复包含优化器，replay 重新采集。
- 直接读取 events 和 CSV：全部指标有限；八个奖励分项累计值之和与 `Train/mean_reward` 一致；
  `params/env.yaml`、`params/agent.yaml`、`model_N.pt` 和导出文件均存在。

冒烟采用 0.12/0.24 秒 episode 以覆盖 reset 和日志边界，因此其回报数值不代表正式 10 秒训练表现。
正式网络冒烟降低了 batch 和每轮更新数，不是 4096 环境完整训练；首轮编译开销也不能当作稳态吞吐。
正式 BONES/4096 环境命令另已通过配置解析检查。原始验证记录在：
`logs/rsl_rl/a3u_flat_supermimic/2026-10-23_19-19-37_retargeted_resume_smoke/validation.json`，
同目录保存完整测试日志；三个 smoke run 均有原生 TensorBoard events。

## 与 supermimic_vibed 的源码核对（2026-10-22）

2026-10-23 再次通过 `git ls-remote` 核实，参考仓库 HEAD 仍为上述 `a1508d42`。以下比较针对当前本地 v2，
不是最初版本，也不是只比较 README。两者属于同一算法路线，但当前本地实现不是它的等价 A3U 移植。

### 已对齐的主体

世界模型均为 `2048×3` 的 SiLU + LayerNorm MLP，预测 70 维局部状态增量；身体由可微 FK 重建。
actor 的 motion encoder 和 decoder 均为 `2048/1024/512/256`，32 维 tanh latent，critic 为 `256/128`。
单帧本体观测均为 99 维、历史 10 帧；目标均为只依赖参考的 `t+1..t+10`，共 730 维。
两者都有运行归一化、8 步世界模型监督、32 步 BPTT、解析奖励/软终止、lambda-return、64 步 replay
预填充和 500 次世界模型预热。默认批量、UTD、学习率和主要梯度裁剪参数也一致。
参见参考 [networks.py](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/supermimic/networks.py)
及 [train.py](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/supermimic/train.py)。

### 会改变训练目标或训练分布的差异

1. **速度奖励的物理量不同。** 参考 `kinematics.py::forward` 返回 link 原点线速度；本地
   `kinematics.py::forward` 默认返回质心线速度，并为仿真侧加入躯干 CoM 随机化。
   两者根状态均用 link 速度，奖励也各自保持两侧一致，但线速度奖励不是同一个函数。
   这是本地沿用 GMT 语义的选择，不能说是复制参考仓库，也不能直接比较奖励数值。
   [参考 FK](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/supermimic/kinematics.py)

2. **critic 信息及归一化不同。** 参考输入含 14 个身体的相对位置误差（42 维），总计 914 维；本地
   `state.py::critic_features` 没有这 42 维，但状态特征增加了上一动作 29 维，总计 901 维。
   参考在整段想象状态上更新 critic 归一化，本地只用真实 replay 起点更新。
   关节和根状态理论上能确定身体误差，但移除显式误差改变了 critic 需要学习的映射；效果尚需消融验证。
   世界模型输入也由参考的 133 维变为本地 162 维（多了上一动作），输出仍为 70 维。
   [参考 MDP](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/supermimic/mdp.py)

3. **世界模型反传的 loss 缩放不同。** 参考 `_wm_err` 对时间求和、除以 batch size，反传后才在日志中
   除以窗口长度 8；本地 `algorithm.py::world_loss` 在反传前就除以有效时间步总数。
   在相同逐步误差且 8 步全有效时，本地 loss 及其原始梯度是参考的 1/8；有 reset mask 时比例还会变。
   Adam 和梯度裁剪意味着参数更新量不一定也是 1/8，但这不是仅有日志显示差异。

4. **reset 与随机化覆盖不同。** 参考训练时加入根位置、姿态、速度和关节位置扰动，并每个 episode
   重采样关节标定偏差；本地从参考状态初始化、只裁到软关节限制，标定偏差在 startup 采样后固定。
   两者摩擦和躯干 CoM 都在 startup 固定，范围相同。没有 reset 扰动可能减弱受扰恢复能力，
   这是待验证的影响，不能仅以 A3U 适配解释。
   [参考 env.py](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/supermimic/env.py)

5. **困难动作采样只在混合比例上相同。** 都是 50% uniform + 40% 当前困难权重 + 10% 历史权重。
   参考只更新 episode 起始 bin，EMA 为 0.2，截断时用平均奖励补尾，历史权重用 0.001 EMA；
   本地更新 episode 中经过的各 bin、先聚合同 bin 样本，EMA 为 0.1，按剩余可达折扣回报归一化，
   历史权重累计后再归一化。两边未访问 bin 的初值也不同。这会改变实际采样分布。

6. **短动作/末尾处理不同。** 参考 policy update 排除剩余不足 32 步的起点；本地允许采到，随后
   对动作结束后的 reward 和 bootstrap 做 mask。因此同样的 32 步 horizon 不代表同样的起点分布。

7. **初始化和动作裁剪不同。** 参考 actor 最后一层是在默认 Linear 初始化上乘 0.01；本地重新采样
   标准差 0.01 的正态分布。对宽度 256 的最后隐藏层，两者权重标准差约差 27.7 倍（不代表最终动作
   或学习速度相差这一倍数）。参考采集时把带噪动作裁到 ±20，本地未加这个裁剪；两者执行器仍有力矩限制。

上述差异中，loss 缩放、critic 特征、reset 扰动和采样器应优先做受控对照；不能在已开始的训练中
静默替换，再将前后曲线称为同一配置。此次源码核对没有修改训练算法或运行中的训练参数。

### A3U 与工程集成差异

- 参考使用 G1 资产和执行器参数；本地使用 A3U 的 29 关节、14 跟踪身体、URDF/USD、PD 和动作缩放。
  这是必要适配。参考接收 30Hz CSV 并重采样到 50Hz；本地要求已经重定向的 50Hz 命名 NPZ，支持
  link/COM 速度元数据并在加载时统一语义，不静默改变动作采样率。
- 参考关闭自碰撞，`use_mujoco_contacts=True`，每次 20ms 仿真调用有 4 个子步；本地开启自碰撞，
  沿用 GMT 的 `use_mujoco_contacts=False`，`sim.dt=5ms`、decimation=4、Newton `num_substeps=2`。
  即使都称 Newton MJWarp、控制频率都为 50Hz，碰撞行为和计算量也不同。
- 参考 replay 常驻 GPU，默认 BF16 并启用 `torch.compile`；本地从 2026-10-25 起 replay 默认
  为 `gpu`，跟随仿真设备，兼容旧的 `cuda` 写法。BF16/compile 仍为可选项；启用 compile 时，
  critic 训练的批量输入特征也编译，各块在 actor backward 后计算。此前记录的训练使用 CPU replay。
- 本地按 Gym task 通过 `scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0` 选择独立训练器，
  增加 `--check`、资产/关节/观测契约检查、恢复时 replay 预填充及逐阶段计时。
- 两边 6D 姿态分量排列不同（参考逐行展平前两列，本地先第一列后第二列），还有关节顺序和模型输入
  差异，不能直接互载 checkpoint。表示排列本身不改变信息量，但训练与部署必须一致。
- 本地已增加 TorchScript/ONNX 导出和 `a3_deploy` 的 C++ SuperMimic controller；已通过数值对照，
  尚未证明训练后策略的部署跟踪效果。参考仓库的展示是其 Isaac Lab 仿真结果。

### 如何理解参考结果

参考 README 自报 G1 的 40 条 LAFAN1 动作在 RTX PRO 6000 上训练约 1.47 小时，完整评估归一化
回报 0.829、0/40 失败；本次没有独立复跑该实验。[参考结果与实验设置](https://github.com/zita-ch/supermimic_vibed/blob/a1508d42c9d1699a52e8233ab16d08c488441ab9/README.md)
本地当前是 A3U、3703 条 bones-seed 动作和 RTX 4090，机器人、数据、碰撞与奖励口径均不相同，
不能据此承诺相同时间或结果。

另外参考训练日志 `sim_rew` 已除以单步奖励上限 0.1，本地 `metrics.csv::reward` 是原始单步值；
本地 0.05 在这个简单换算下对应 0.5，**仍然不是完整动作评估 return**。两边完整评估都从首帧开始、
无噪声、摩擦为 1，并以完整动作理论回报归一化，提前失败的剩余步数按零计分。只有在相同机器人、
数据和奖励口径下，这类完整评估才适合对照性能。

## 论文分析与实现取舍

论文利用不同动作共享同一机器人动力学这一点：参考动作决定目标，但不改变状态与动作到下一状态的
物理映射。因此，跨动作复用世界模型比为每个动作重新依赖大量 model-free 采样更有吸引力。
数据来自常规仿真器，梯度来自学习到的模型；不需要对接触求解器求导。参见论文 §3、图 2。

这里最需要检验的假设是**模型导数是否适合控制**，而不仅是下一帧预测误差是否小。策略可能利用模型
的错误取得虚假的高回报。实现保留在线补充仿真数据和短时域 rollout；后续实际训练时应同时检查
世界模型误差、真实仿真回报、失败率和长动作稳定性。仅有下降的世界模型 loss 不能证明复现成功。

critic 的用途是给短时域末端提供未来价值，因此冻结 critic 参数时仍必须保留其输入梯度。
软终止概率让存活权重也能传播梯度。这里分别测试了模型参数冻结、终端价值反传和终止后的回报截断，
避免写成“世界模型上运行 PPO”或将整个模型放在 `no_grad()` 中。

论文的加速实验使用 G1、指定筛选后的动作库与 H100；A3U 的执行器、碰撞几何和当前本地动作集不同。
论文 §4.1 也区分了 GPU 型号、数据规模和计算口径。**本实现没有证据支持在 A3U 上达到论文速度或成功率。**
本任务实现主线全参考跟踪，并提供逐动作完整评估入口；附录 B/G 的多接口速度控制实验、分布式训练和
论文动作库上的基准实验未包含在此任务中。

## 代码对应关系

以下路径均相对于 GMT 根目录。

- `supermimic/config.py`：单 GPU 网络与超参数，位于
  `source/whole_body_tracking/whole_body_tracking/` 下；支持 `agent.*` 配置覆盖。
- `supermimic/models.py`、`state.py`：紧凑残差动力学、运行归一化、motion encoder/decoder、critic，
  以及本体观测、参考编码、跟踪奖励和解析软终止。
- `supermimic/kinematics.py`、`geometry.py`：从 A3U URDF 构建可微 FK，读取训练 USD 合并固定连杆后的
  CoM；处理 xyzw 四元数、SO(3) 增量、link/COM 速度转换。
- `supermimic/algorithm.py`：论文公式 (1) 的自回归拟合、公式 (2) 的 BPTT 策略目标、公式 (3) 的
  lambda-return。critic 的目标每次 rollout 只计算一次，没有 EMA target critic。
- `supermimic/replay.py`、`reference.py`：按环境、时间保存 transition；通过 motion id/frame 索引复用动作库。
  物理失败和时间截断均阻断回放窗口；不再重复保存完整刚体状态和带噪观测。
- `supermimic/sampling.py`：一秒时间 bin、低回报优先和历史权重混合的复位采样。
- `supermimic/runner.py`：采集/更新调度、累计 episode 指标、TensorBoard、checkpoint、恢复和 actor 导出。
- `supermimic/evaluation.py`：逐动作从首帧完整评估，处理自动 reset、末批填充和提前失败；输出 JSON/CSV。
- `tasks/supermimic/`：独立 Gym 注册、A3U 配置、随机化参数记录、仿真状态读取和 reset 前末状态捕获。
- `scripts/train.py` → `scripts/rsl_rl/train.py`：公共训练入口，按 task 注册选择 runner。
- `scripts/supermimic/play.py`、`evaluate.py`：已有播放和完整评估工具。
- `tests/test_supermimic*.py`：CPU 数值测试、独立 MuJoCo FK/Jacobian 比对、A3U NPZ 映射、编译等价性
  和环境接口契约测试。

## 默认算法设置

网络宽度与训练参数依据论文表 A.4/A.5：

- 世界模型隐藏层 `(2048, 2048, 2048)`；8 步自回归拟合，每次 10 个 minibatch，每批 2048 个窗口。
- motion encoder 和 decoder 各 `(2048, 1024, 512, 256)`；32 维 tanh latent；critic `(256, 128)`。
- 想象时域 32 步，每批 4096 条；观测历史和参考窗口均为 10 帧。
- Adam 学习率 `2e-4`，actor betas `(0.9, 0.95)`；`gamma=0.99`、`lambda=0.95`。
- critic 每次 5 epoch、4 个打乱的 minibatch；全局梯度范数限幅 1，actor 再逐元素限幅 0.1。
- 采集动作加入标准差 0.1 的高斯噪声，回放存储实际执行的动作；想象时 actor 不加入动作探索噪声，
  但继续加入表 A.1 的传感器噪声。
- 每环境回放容量 1000 步；学习率在 250,000 次更新内余弦衰减至 0.03 倍，之后不再下降；
  默认更新总数 320,000，与 vibed 更新轮次一致。

论文没有明确说明 UTD 的分母单位。本实现定义 `update_to_data=0.4` 为每个并行仿真步对应 0.4 次
完整世界模型/策略更新，因此每次更新交替采集 2、3 步。首次更新或恢复后先填充至少 64 步回放
（`warmup_steps`，且不少于世界模型窗口/观测历史长度）。前 500 次迭代只采集并拟合世界模型
（`world_only_iterations`），之后才更新策略与 critic。这两项预热默认来自 vibed，不是论文明确要求。
世界模型/actor 运行归一化由真实采集更新，critic 归一化由 H+1 个想象状态更新。

## A3U 状态、奖励和仿真边界

保留 GMT A3U 的 29 个主动关节顺序、14 个跟踪刚体、PD 参数和动作缩放；资产统一为被动足
USD。原版任务的 root/anchor 为 `pelvis_link`。物理步长 0.001s、decimation 20，对应 50Hz 控制。

- 物理状态 79 维：33 维关节位置、33 维关节速度，以及 pelvis 的位置/xyzw 姿态/线速度/角速度
  共 13 维；另附 29 维上一动作，总计 108 维。位置减去环境 origin；**根线速度在 link 原点处**。
  各刚体姿态和速度由 FK 求出，模型不能将身体各段预测成相互脱离的姿态。
- 模型输入去除全局 xy 和 yaw，以局部增量预测下一状态；姿态使用 SO(3) 的三维增量，输出共 78 维。
  世界模型使用 SiLU + LayerNorm；输入和输出增量均用运行均值/方差归一化，loss 按维度/batch 平均、时间求和，
  增量标准差另设误差尺度下限，避免几乎不动的维度主导 loss。
- 单帧观测 99 维，历史为 `[N, 10, 99]`，从旧到新。包括相对默认关节位置、关节速度、pelvis 局部
  角速度、重力方向、上一动作和参考根姿态相对机器人根姿态的 6D 表示。actor 不接收机器人全局位置。
- 参考输入为 `t+1..t+10`。每帧 73 维：根相对当前**参考帧**的位移、heading 下的 6D 姿态、根局部
  线/角速度、关节位置/速度；展平为 730 维。该编码只依赖参考动作。当前机器人跟踪位置误差只供
  privileged critic 和奖励使用。
- context 为 33 维：机器人摩擦系数、29 个关节标定偏差、躯干 CoM 三轴偏移。
  同一个采样值写入仿真并记录，actor 不直接接收 context。
- 奖励采用 6 个跟踪项、动作平滑项和权重为 -2 的关节越界项；身体姿态/位置沿用 BeyondMimic 的
  root 平移/yaw 对齐，根跟踪项使用全局误差。没有 SONIC 的额外 VR/能量/加速度等奖励。
- **所有奖励项乘 `dt`**，依据表 A.6 页脚对表 A.2 的说明。`TrackingMath.reward()` 已乘 `dt`；
  `capture_reward()` 除去一次 `dt` 后交给 Isaac Lab RewardManager，由后者乘回。
  最优单步上限是 `5 × 0.02 = 0.1`，解析和仿真接口只计算一次时间积分。
- 物理终止只检查 pelvis 高度偏差大于 0.25m 或投影重力 z 差大于 0.8；即时判断，不使用原任务的
  连续多步计数。动作末帧和 10s 时间上限另外作为 truncation；末端偏差不触发终止。
- 想象中的存活概率使用上述高度/倾斜误差的两个 sigmoid 乘积，温度分别为 0.02/0.04。
  不再训练独立终止头；训练起点必须剩余完整 H 步，参考未来窗口可钳制到末帧。
- 关闭推力、参考帧时间抖动、额外质量/关节摩擦/armature 随机化。物理自碰撞仍开启，移除的是碰撞奖励。

`SuperMimicEnv.step()` 在执行前保存 `s_t`、context 和动作索引；奖励回调在物理结束、自动 reset
之前保存真实 `s_(t+1)`。训练不使用 reset 后的新初始姿态监督刚才的动作。
新 motion 的第一帧不会被 command 更新重复推进，末帧也不会在想象中无限重复赚取奖励。

NPZ 可能来自两条不同的数据生成路径：A3U retarget v2 对 link 位置作有限差分，旧 Isaac Lab
导出器读取 COM 速度。`reference_velocity=auto` 优先识别 `body_velocity_reference=link/com` 元数据，
其次将 `retarget_version=2` 且 `target_robot` 以 `a3_ultra` 开头的文件按 link 处理，其余按旧 COM
格式处理。其他数据生产器可显式传入 `env.commands.motion.reference_velocity=link` 或 `com`。
同一动作库允许两种格式混用，加载时打印各格式数量；内部统一为 link 速度，reset 写入 Isaac Lab 前
再转换为 COM 速度，恢复 checkpoint 会核对各动作的速度约定。

参考身体状态由根状态、`q/dq` 和当前 A3U 资产重新计算，因此姿态/速度满足同一运动学链，不直接采用
NPZ 内各刚体的独立速度通道。仓库示例的根速度与位置有限差分吻合，确认属于 link 格式；重建身体位置
与保存位置最大差约 1.5mm，姿态一致。历史 v2/v3 奖励使用 FK COM 速度，而 revision 4 使用 FK link
原点速度。二者是不同物理量，该例分量差可达约 1.25m/s；跨版本分数需要按同一奖励定义重评。
实现不改写动作文件，也不改变现有 SONIC 的数据加载方式。

## 论文未给出细节与本地适配

以下项目不是作者实现的逐位拷贝：

1. 紧凑状态、局部 SO(3) 残差、运行归一化、SiLU + LayerNorm、解析软终止与预热参考第三方仓库。
   actor/critic 保留 ELU。世界模型最后一层零初始化，未拟合前输出采集到的平均增量。
   这些是具体实现选择，不代表论文已经规定的唯一实现；仍需训练后检验预测精度和控制梯度质量。
2. 随机化范围遵循表 A.3，但在 **startup 为每个环境采样，之后跨 episode 固定**。
   这是对当前 Newton/Isaac Lab 后端的适配，避免频繁在线修改惯性参数。
   记录值与写入值的 CPU 接口测试已完成，Newton 训练已启动并执行该 startup 配置；随机化稳定性和
   对策略鲁棒性的作用仍需后续评估，不能由一次启动成功推断。
   默认 Newton 使用连续摩擦；PhysX 材质接口使用 64 桶。Newton MJWarp 对相同 priority 的接触面取
   最大摩擦，因此仅在 SuperMimic 内把地面摩擦设为随机范围下限 0.3，使实际接触系数等于记录的机器人
   系数，而不是被原地面 1.0 抬高。播放/评估显式把机器人与地面均设为 1.0；PhysX 保持地面 1.0 与 multiply。
3. 当前回放每条 transition 为 1078 字节，4096 环境 × 1000 步约 4.11 GiB（仅回放张量），默认保存在训练 GPU。
   `agent.replay_device=gpu` 跟随仿真设备（例如 `cuda:1`），旧的 `agent.replay_device=cuda` 含义相同。
   `agent.replay_device=cpu` 可显式使用 CPU；显存预算还需加上动作库、仿真、网络、优化器和反传图。
   `agent.compile_kernels=true` 可编译世界模型 loss、想象单步、批量 FK 奖励和 critic 训练输入特征；
   critic 特征仍在 actor backward 后分块构造，末端 bootstrap 保留原有梯度路径。
   `agent.amp_dtype=bf16` 只将 CUDA MLP 置于 BF16 autocast，几何保持 FP32，CPU 自动回退 FP32。
   四个 SuperMimic 任务默认开启编译和 BF16，GPU replay 也保持默认开启；PPO 配置不变。
   可用 `agent.compile_kernels=false agent.amp_dtype=none` 显式关闭前两项。
   首次编译时间应与后续迭代时间分开评估，不能据此推断长期吞吐量。
4. 复位采用参考帧、无额外初始姿态/速度扰动；关节仍由 GMT 复位代码裁到软限制内。
   return sampler 的 EMA 取 0.1，按剩余参考长度/episode 长度的可达折扣回报归一化；这些细节为实现选择。
   原动作目录 `config.yaml` 仍控制加载哪些文件，但原 SONIC 的文件夹采样权重由新回报采样器替代。
5. 输入必须是已重定向到 A3U、50Hz 的 GMT 动作数据。按 `joint_names`/`body_names` 映射，识别
   `wxyz`/`xyzw`。不在训练中静默重采样，不修改数据，也没有套用论文 G1 数据集的筛选结果。
6. **checkpoint 格式为 v2，旧版权重不能直接加载**：状态、观测、参考编码和模型结构均已改变。
   checkpoint 保存模型及归一化统计、优化器、采样统计、随机数状态、资产 hash 和关节/刚体/动作契约。
   恢复时无论迭代计数是否为零都重新采集 replay，不恢复仿真状态，因此是继续优化，不是逐位恢复。
   加载会检查动作库路径/长度及机器人契约；导出 actor 包含归一化统计，输入仍是未归一化的历史/目标。
7. 只支持单进程学习；训练后端为 Newton MJWarp，另提供 Isaac Sim PhysX 播放配置。
   导出 actor 支持 TorchScript 和用于 `a3_deploy` 的 ONNX，输入是历史/目标，不包含世界模型或 critic；
   尚未进行实机执行器验证。

## 只检查代码，不运行训练

使用现有 `gmt_newton` 环境，不需要 `uv sync` 或更新训练依赖。
在仓库根目录执行：

```bash
conda activate gmt_newton
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
  PYTHONPATH=source/whole_body_tracking \
  python -m unittest discover -s tests -v

python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0 --check \
  --num_envs 2 --viz none

python scripts/supermimic/evaluate.py --check --num_envs 2
```

`--check` 在导入 Torch 之前隐藏 GPU，跳过 launcher/Kit，验证任务注册和配置后打印
`simulation_launched: false`。不会实例化环境、模型或优化器。它不等价于一次真实仿真验收，
也不会遍历加载大型动作目录。导入 Warp 时可能输出“无 CUDA 设备”的诊断，这是隐藏 GPU 后的预期结果。
当前 `--check` 仅用于 SuperMimic；对其他任务传入此选项会在启动训练器之前报错。
评估入口的 `--check` 同样不运行仿真，可以省略 checkpoint。

## 训练命令

以下为通用操作说明；本次实际训练配置与进度见前文。

2026-10-25 性能改动已通过标准入口冒烟：`data/`、4096 环境、1000 步 GPU replay、
世界模型 batch=2048、想象 batch=4096、H=32、Inductor + BF16。测试共 8 轮，
仅为快速覆盖策略阶段将 `agent.world_only_iterations=1`；默认预热配置没有改动。
7 次策略更新的 loss/梯度均有限，PT、ONNX、RKNN 和 TensorBoard 日志正常生成。
结果已移入独立冒烟目录，避免默认恢复时选到测试权重：
`logs/rsl_rl/a3u_flat_supermimic_smoke/2026-10-25_00-28-52_gpu_replay_critic_compile_smoke/`。

RTX 4090 上，第 3–8 轮（排除首次编译）平均 **0.624 s/iter**，范围 0.566–0.691 s；
采集、世界模型更新、策略/critic 更新分别平均 0.228、0.136、0.260 s。
PyTorch allocated 峰值 15.66 GiB，reserved 峰值 18.24 GiB；这些不包含框架外的 CUDA 分配。
这是短时冒烟数据，并非长期训练吞吐基准。独立 critic 特征测试使用 9×4096 个状态，
按 32768+4096 分块：eager/compiled 最大绝对误差 3.58e-7，无梯度训练特征的构造耗时
从 23.1 ms 降至 3.6 ms（预热后各测 10 次，包含 goal 与拼接）；该比例仅适用于此计算段。

最短命令如下，使用任务默认的单条示例动作 `example/a3/CGC_Sideways_Posture_00122.npz`，
默认并行环境数为 4096。示例路径相对于代码仓库定位，不依赖调用者的工作目录。

```bash
python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0
```

使用自己的动作集时指定 `--motion_file`：

```bash
conda activate gmt_newton
# 使用本机已经接受 Omniverse EULA 的环境设置。
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-v0 \
  --motion_file data/bones-seed \
  --num_envs 4096 --viz none --logger tensorboard --run_name bones_retargeted
```

若显存不足，可先检查较小配置；它会改变论文批量设置，需在实验记录中标注：

```bash
python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0 --check \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 256 --viz none \
  agent.world_batch_size=128 agent.imagination_batch_size=256
```

如需关闭编译和 BF16，也可以先只解析配置，不启动训练：

```bash
python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0 --check \
  --num_envs 2 \
  agent.compile_kernels=false agent.amp_dtype=none
```

当前训练输出位于 `logs/rsl_rl/a3u_flat_supermimic/<时间戳>_<名称>/`，包含直接写入的
TensorBoard events、`params/env.yaml`、`params/agent.yaml`、`robot_layout.json`、
`supermimic_contract.json`、诊断 `metrics.csv` 和 `model_<iteration>.pt` 检查点。
每次保存检查点，自动在 CPU 上导出以下固定文件，ONNX 和 RKNN 各只保留最新一组：

```text
exported/
  policy.onnx                 policy.rknn
  supermimic_encoder.onnx     supermimic_encoder.rknn
  supermimic_decoder.onnx     supermimic_decoder.rknn
  policy.manifest.json        rknn_manifest.json
  rknn_export.log
```

完整策略输入为 `observations[1,1720]`，输出为 `actions[1,29]`。
split encoder 接收 `cmd_flat[1,730]`，包含目标归一化、encoder 和 `tanh`，输出 `motion_token[1,32]`；
split decoder 接收 `proprio_flat[1,990]` 和 `motion_token[1,32]`，包含历史归一化及 decoder，输出原始 action。
`observations = concat(proprio_flat, cmd_flat)`；历史按从旧到新排列，输入均为未归一化的策略特征。
通过三组 PyTorch/ONNX Runtime 数值对照，以及完整模型与拆分串联的对照后，才发布整套 ONNX。
manifest 记录各图的接口、SHA256、源 PT 和验证误差。RKNN 用仓库现有 Toolkit2 转换器逐图校验后发布，
某个 RKNN 转换失败时保留此前成功的整套 RKNN，版本以 `rknn_manifest.json` 为准。
下一次成功导出会清理同一 `exported/` 内带 SuperMimic provenance 的旧 `model_<iteration>.onnx`
及对应 manifest；PT 检查点和其他 run 不受影响。
导出模型不添加动作裁剪；部署配置使用 `normalization.clip_scales.clip_actions: .inf`，通过公共输出通路执行原始策略动作的缩放和偏置。
YAML 与 GMT、SONIC 共用 `PolicyFile`、`control`、`normalization` 结构及按身体部位分列的数组排版；关节顺序和训练参数保持一致。
正常完成时还生成原有 TorchScript `exported/policy.pt` 和 `exported/policy.json`。
`config.json` 与 `model_final.pt` 保留。
已运行的 Python 进程不会热加载这一修改；旧检查点可通过现有导出入口单独转换，不需要动作文件：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python scripts/supermimic/export_deploy.py \
  --checkpoint /absolute/path/model_33000.pt \
  --onnx_only --output /absolute/path/exported_bundle
```

启动 TensorBoard：

```bash
conda activate gmt_newton
tensorboard --logdir /home/yanbo/work/code/crc/gmt/logs/rsl_rl/a3u_flat_supermimic --port 6006
```

`Train/mean_reward` 是累计 episode 回报均值，`Train/mean_step_reward` 是单步奖励；
`Episode_Reward/*` 是累计回报分项，`Tracking/*` 是真实采集误差，`Loss/*` 和 `Imagination/*`
记录优化状态。预热阶段没有 actor/critic loss。`export_tensorboard.py` 仅供旧 v2 CSV 的历史回填，
不参与当前训练；旧 `experiment.py` 分阶段 supervisor 也不用于当前训练。

终端按类别分块，同类指标每行最多 3 项，显示采集/学习耗时、训练阶段、网络损失、累计
episode 回报及分项、失败率、跟踪误差、总步数和耗时。默认每轮输出，并每轮记录
TensorBoard，与 GMT 其他任务保持一致。前 500 轮仅更新世界模型，第 501 轮开始更新 actor/critic；
因此预热阶段的回报不代表策略学习效果。ETA 在策略阶段开始后按本次进程的策略迭代耗时估算，
避免用较快的预热速度推算整个训练。运行中的 Python 进程不会自动使用修改后的日志代码。

动作表沿用 GMT 的默认间隔，每 200 个向量环境采样步输出最差 100 条已观测动作
（`agent.motion_stats_interval=200`；设为 0 关闭表格；默认 UTD 下约每 80 个 iteration 一次）。
按真实采集的 root-relative MPJPE 降序排列，同时显示完整相对文件名、动作时长、根部 XY 误差、
关节 RMS、失败率、平均 episode 秒数、采样概率和累计完成 episode 数。
误差与完成轨迹统计按报告窗口求均值后做 EMA 0.2，首个有效窗口直接采用实测值；
没有完成 episode 时相应列为 `-`，未观测的动作不参与排名。终止帧归入重置前的动作。
表格以外，`motion_stats.csv` 保存所有已观测动作的最新排序和完整路径，统计随 PT 恢复。
旧 PT 缺少这些诊断时从恢复后重新积累，不改变采样或训练算法。

注意旧 PPO 日志的 `Episode_Reward/*` 经 Isaac Lab RewardManager 除以最大 episode 秒数；
这里的同名分项是累计回报，分项之和等于 `Train/mean_reward`，直接对比两者的分项数值前
需要统一口径。两个任务的奖励项和权重也不同，累计总回报并非相同的评分标准。

```bash
python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0 \
  --motion_file data/bones-seed --resume \
  --load_run '<此前运行目录名>' --checkpoint model_1000.pt \
  --max_iterations 320000 --viz none --logger tensorboard

python scripts/supermimic/play.py \
  --checkpoint /absolute/path/model_final.pt \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 1 --max_steps 1000 --viz newton_gl

# Newton 物理 + Kit 可视化播放（保留原生被动弹簧）：
python scripts/supermimic/play.py \
  --checkpoint /absolute/path/model_final.pt \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 1 --max_steps 1000 --viz kit \
  physics=newton_mjwarp renderer=isaacsim_rtx
```

恢复时需使用相同网络/优化配置，runner 会检查动作库和算法配置；允许修改总目标迭代数、
保存频率、日志参数和编译/精度选项。`max_iterations` 是恢复后的总目标更新次数。
播放默认无传感器噪声；
加 `--sensor_noise` 可测试训练时的噪声输入。

## 完整动作评估

播放有交互与时间限制，不能代替成功率评估。以下为逐动作评估命令：

```bash
python scripts/supermimic/evaluate.py \
  --checkpoint /absolute/path/model_final.pt \
  --motion_file data/bones-seed --num_envs 64 --viz none \
  --output logs/rsl_rl/supermimic_evaluation.json
```

每条动作从第 0 帧开始，仅运行一次；固定 seed，关闭观测噪声/标定偏差/CoM 随机化，摩擦为 1.0，
取消训练用的 10s timeout。物理失败结束该动作；正常动作运行到最后一帧。已经结束的槽位即使发生自动
reset 也不重复计分；末批填充槽位不进入结果。异常提前截断、帧跳跃或重复会报错。

JSON 包含汇总与逐动作结果，CSV 包含逐动作路径、帧数、执行步数、完成状态、失败帧、总回报和归一化回报。
归一化分母为完整动作的理论上限 `5 * dt * (frames - 1)`；提前失败后的缺失步算零，不能用存活时间缩短
分母来虚增回报。成功率定义为到达末帧且无物理失败的动作比例，汇总回报为各动作归一化回报的算术平均。
这提供统一的本地评估协议；当前记录尚无完整动作库的最终评估结论。

## 代码阶段验证范围

CPU 检查包括真实 A3U 示例 NPZ 的关节/刚体名称与四元数转换、奖励与终止计算、奖励 `dt` 尺度、
终端 critic 梯度、世界模型冻结、自回归窗口遮罩、环形覆盖后的历史恢复、复位帧时序、
随机化 context 与模拟接口写入一致、return sampler、配置隔离、checkpoint 和导出模型输出一致性。
两段学习 phase 的接口在阻止 optimizer 更新的条件下执行检查。旧测试也运行回归。

v2 额外检查包含：独立 MuJoCo URDF 解析的 FK/Jacobian（只执行 `mj_forward`，没有 `mj_step`）、
COM 速度转换、FK 有限差分梯度、yaw 等变性、actor 全局位置不可见性、局部旋转增量还原、
运行统计恢复、预热/恢复回放调度、紧凑回放字节数、CPU AOT 编译输出与梯度等价性、长于 10s 的
模拟评估流程和提前失败/末批填充。代码阶段之后，CUDA BF16 和 Inductor 已在实际训练中运行。

本次 64 项 CPU 测试通过。新增 Python 文件的 Ruff 检查、格式检查和编译检查通过；Newton/PhysX
配置解析、评估 `--check`、可选编译/BF16/CUDA 回放的配置覆盖均通过，检查结果均为
`simulation_launched: false`。
统一入口检查覆盖算法分派、参数原样转发、默认动作路径、旧入口兼容，以及不支持 `--check` 的任务
在启动训练器之前退出。

这些 CPU 测试证明代码级闭环与上述数学/接口性质。之后的 GPU 仿真、真实训练及 C++ MuJoCo
预检进度见前文；尚未完成收敛和部署跟踪验收，也未进行 PhysX 物理回放或实机测试。
