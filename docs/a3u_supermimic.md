# A3U SuperMimic 代码复现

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

## 训练与部署验证进度

本节为 2026-10-22 的固定快照，后续状态以日志和完整评估报告为准。
实际任务加载 3703 条动作、1,710,187 帧，4096 个并行环境，使用 `gmt_next`、RTX 4090、BF16 MLP、
FP32 几何、Inductor 和 CPU replay。日志目录：
`logs/supermimic/A3U/2026-10-22_22-27-44_614791_bones_full_v2/`。

- 500 次世界模型预热完成，策略更新已经运行；第 1522 次采集单步 reward 为 0.05635，世界模型 loss
  为 0.1862。两者是训练指标，不是完整评估回报，也不能证明收敛。
- 每个 phase 去掉最初 5 次后，预热平均 0.554s/次；策略阶段平均 0.872s/次、P95 为 0.971s。
  此统计同步 CUDA，包含采集/世界模型/策略/critic，排除 checkpoint 与日志写入；首次编译开销另计。
  逐次数据见运行目录的 `metrics.csv`，整卡显存等见 `gpu_metrics.csv`。
- `logs/supermimic/training_report/` 中保存训练曲线与汇总；2000 次只是首阶段边界，之后仍需完整
  动作评估、继续优化及重复评估来判断稳定性和实际跟踪质量。
- `a3_deploy/build-supermimic` 的 14 项回归测试通过。32 帧、3 次 reset 的 Python/C++ 对照中，
  观测最大绝对误差为 `7.18e-7`，动作 `5.22e-8`，PD 目标 `2.96e-8`。
  证据见 `logs/supermimic/deploy_preflight/parity.json`。
- 仅两次学习迭代的预检权重在 C++ MuJoCo 仿真中会跌倒。另发现部署预检/HOLD 的固定底座逻辑会恢复
  默认基座位置和朝向，不能把该启动状态当作参考状态初始化；这一问题的后续修正见下文。
  这次预检只证明程序链路能运行，不证明策略训练质量或实际部署效果。

### 第 2000 次迭代的完整评估与部署检查

首阶段正常结束，累计 20,742,144 个环境 transition，学习循环（含 replay 预填充、首次编译和最终
保存/导出）耗时 1815.39s。使用同一份完整动作库进行独立无噪声评估，4096 个并行槽位、seed=42：

- 共 3703 条动作，每条从首帧运行一次；3634 条完成、69 条失败，完成率 **98.1366%**。
- 各动作等权平均的完整动作归一化回报为 **0.670221**。这与训练日志原始单步 reward 不同。
- 逐动作结果和失败帧见 `logs/supermimic/evaluation_2000.json` 及同名 CSV。
- 这只是一次评估，不足以证明收敛。已从该 checkpoint 继续到第 4000 次，保持原训练算法和超参数。
  第二阶段目录为 `logs/supermimic/A3U/2026-10-22_23-14-06_571876_bones_full_v2_stage2/`。
  持续整卡监控仍写入第一阶段目录的 `gpu_metrics.csv`。

部署验证使用真实 `a3_deploy` FSM、C++ ONNX controller 和 MuJoCo 后端，硬件支持在测试构建中关闭。
新增显式 `--reference-initialization`：仅允许仿真、离线动作和 `--auto track`，在预检完成、进入
策略前写入完整参考 `q/dq`、根位置/姿态及 link 线/角速度，同时保留仿真时间。该路径有回归测试，
测试覆盖时钟、反馈序号、局部角速度、位置/速度和释放底座；原有 14 项部署测试全部通过。
评估脚本还检查第一帧确实是指定的参考状态，避免成功运行却评估了错误的初始条件。

第 2000 次权重在示例动作 `CGC_Sideways_Posture_00122.npz` 上完整运行 12.66s，无高度/倾斜失败，
关节 RMSE 0.1817rad，根位置 RMSE 2.7543m，根姿态 RMSE 0.1166rad；C++ ONNX 推理平均 1.84ms。
**未跌倒并不代表位置跟踪准确**。详见 `logs/supermimic/deploy_2000_reference/evaluation.json`。

固定部署样本保存在 `logs/supermimic/deployment_suite.json`：按 walk/run/jump/dance/kneel/turn 文件名
类别，用 seed=42 在 3–30s 动作中抽取 6 条，不依据回报筛选；另加入本次完整评估最低回报的 2 条
压力样本。原部署 MuJoCo 模型、完整参考初始化下的结果：

- 6 条分类抽样均未触发高度/倾斜失败；两条压力样本分别于 0.462s 和 1.918s 触发失败。
- 分类样本关节 RMSE 为 0.191–0.444rad；跑步样本根位置 RMSE 达 4.098m，仍有明显位置漂移。
- 这些是训练动作的跨仿真器测试，不是泛化成功率或全库部署成功率。
  详见 `logs/supermimic/deploy_suite_2000/summary.json`，后续 checkpoint 应重复同一套样本。

首轮失败诊断见 `logs/supermimic/reference_diagnostics_2000.json` 及 CSV。69 条失败中 41 条在前 2s
发生；初始根速度超过 2m/s 的 66 条动作有 23 条失败。失败组前 1s 最大关节速度的中位数为
13.64rad/s，完成组为 5.09rad/s。这是参考动作特征与当前策略结果的相关性，不能证明数据无效或
确定失败原因，也没有据此剔除动作。两组平均 IK 位置误差的中位数分别为 4.37mm 和 5.30mm，
不能简单地把所有失败归因于 IK 误差。

部署模型核对保存在 `logs/supermimic/deployment_model_diagnostics.json`。两侧 URDF 的 SHA256 相同，
总质量均约 60.0065kg，但实际训练 USD 是 29 关节模型，部署 MJCF 有 63 个铰链（部署配置控制其中
31 个，包含两个头部关节）。原部署 MJCF 的地面/碰撞摩擦为 1.5，当前训练评估为 1；部署关节
armature 为 0，而训练 hip-pitch 为 0.06647、knee 为 0.12034；部署还包含额外被动阻尼和摩擦损失。
导出的策略 PD 参数与训练一致，但这些模型差异仍存在。它们需要独立受控对照，不能直接断定是
当前位置漂移的原因；固定部署套件继续保留原模型。

### 第 4000 次迭代的训练、完整评估与部署

第二阶段已正常结束，累计 41,484,288 个环境 transition，该阶段学习循环耗时 1679.89s。
两个阶段合计 3495.28s（含 replay 预填充、编译和最终导出，不含独立评估及程序初始化）。
稳定策略阶段平均 0.8465s/次、P95 为 0.9546s；平均采集、世界模型更新、策略/critic 更新分别为
0.2872s、0.3158s、0.2435s。完整逐次计时和曲线见 `logs/supermimic/training_report/`。
第 2001–3000 次与 3001–4000 次的单步 reward 均值分别为 0.063640、0.068691，仍提高 7.94%，
尚不符合训练窗口稳定判据。第二阶段整卡 10s 采样的显存峰值为 17,723MiB，最高温度 64°C，
平均功耗 232.14W；包含桌面等其他进程的占用，不能当作训练进程自身的精确峰值。
详细采样范围见 `logs/supermimic/training_report/gpu_summary_4000.json`。

相同全库协议下，完整动作归一化回报由 **0.670221 提高到 0.755268**；3688/3703 条完成，
完成率 **99.5949%**，失败从 69 条降为 15 条。58 条旧失败恢复，4 条原本完成的动作新出现失败；
3458 条回报提高，245 条下降。逐动作差异见 `logs/supermimic/comparison_2000_4000.json` 及 CSV。
评估循环耗时 622.98s，不含环境初始化；本次仍有显著提升，且只有两个评估点，不能判断收敛。

同一部署套件完成 7/8 条，两个高速压力样本均从失败转为完整运行；但 walk 样本在 3.778s 新出现
高度失败（偏差 0.25058m，随后倾倒）。该动作在训练仿真中两次均完成，完整回报由 0.7591 提高至 0.8261，说明训练指标
改善并不保证跨仿真器表现同步改善。run 样本的全程根位置 RMSE 从 4.098m 降到 3.310m，仍然较大。
结果见 `logs/supermimic/deploy_suite_4000/summary.json` 和
`logs/supermimic/deployment_comparison_2000_4000.json`。失败样本的 RMSE 只统计到各自失败时刻，
不能将其较短区间的误差直接当作完整轨迹精度改善。
walk 的根高度、倾斜误差和关节误差轨迹见 `logs/supermimic/deployment_walk_comparison.png`。
第 4000 次权重的 32 帧/3 次 reset Python–C++ 数值对照也通过：观测最大误差 `1.31e-6`、
动作 `1.67e-6`、PD 目标 `7.23e-7`，证据在 `deploy_suite_4000/walk_bundle/parity.json`。

实验已从 4000 次权重继续到 6000 次，保持算法、完整训练动作库、评估初始化和失败阈值不变。

### 第 4000 次权重的部署参数对照（2026-10-23）

新增 `scripts/supermimic/diagnose_deploy.py`，将已有部署模型和配置复制到独立输出目录，固定权重、
动作、完整参考初始化、控制频率和失败阈值，仅修改指定物理参数。先复跑原模型，检查完成状态、
首次失败帧、全程关节 RMSE 和失败前根位置 RMSE 与正式测试一致，再运行参数变体。
8 条动作的原模型复跑均通过一致性检查；原模型、默认配置和训练参数没有改动。

- 原模型：7/8 完成，walk 在 3.778s 失败。
- 仅将 29 个策略关节的 armature 设为训练值：8/8 完成。
- 仅将模型中地面/碰撞的滑动摩擦系数从 1.5 改为 1：8/8 完成。
- 同时修改上述两项：8/8 完成。
- 仅将 29 个策略关节的额外被动阻尼设为 0（保留策略 PD 的 kd）：7/8 完成；walk 恢复，kneel
  在 3.954s 新出现失败。

这证明该 checkpoint 的跨仿真器稳定性对这些参数敏感，尚不能确定唯一原因，也不是部署模型校准的
结论。各变体的 run 样本根位置 RMSE 仍为 3.17–3.46m，修复跌倒没有解决全局轨迹误差。
结果见 `logs/supermimic/deployment_ablation_summary_4000.json`，每个变体保留 XML、配置、完整轨迹
和指标。正式收敛实验仍使用原模型，完成数仍记为 7/8；不会用参数对照的 8/8 替换它。
部署报告现记录策略、MJCF、仿真可执行文件的 SHA256，并将仿真工作目录设为对应输出目录，
以便保留 MuJoCo 运行日志而不污染仓库根目录。

```bash
python scripts/supermimic/diagnose_deploy.py \
  --bundle logs/supermimic/deploy_suite_4000/walk_bundle \
  --original_run logs/supermimic/deploy_suite_4000/walk \
  --output logs/supermimic/new_walk_diagnostics
```

另对全部 3703 条参考动作检查训练 URDF 位置范围和训练配置的关节速度上限，结果在
`logs/supermimic/reference_physical_bounds.json` 及 CSV。最大位置越界仅 `3.80e-6 rad`，没有超过
`1e-5 rad` 的动作；第 4000 次的 15 条失败中，6 条首帧速度超过配置上限，12 条在某处超过。
但完成的 3688 条中也有 1018 条在某处超过速度上限，不能据此直接判定失败原因或实机不可行。
本检查没有过滤或修改训练动作。

`scripts/supermimic/render_trace.py` 可将已保存的 C++ trace 用 A3U FK 重建为骨架回放，不重新运行
物理仿真。输出使用同一坐标系和坐标轴范围，虚线为参考动作，实线为测量状态；只减去公共初始 XY
以方便读图，不逐帧对齐机器人位置。第 2000/4000 次 walk 对比保存在
`logs/supermimic/deployment_walk_replay_2000_4000.gif`，旁边的 PNG 是末帧，JSON 记录输入和回放参数。

```bash
python scripts/supermimic/render_trace.py \
  logs/supermimic/deploy_suite_2000/walk \
  logs/supermimic/deploy_suite_4000/walk \
  --output logs/supermimic/new_walk_replay.gif
```

### 第 6000 次迭代的完整评估（2026-10-23）

第三阶段正常结束，累计 62,226,432 个环境 transition，该阶段学习循环耗时 1683.86s。
第 4001–5000 次和 5001–6000 次原始单步 reward 均值为 0.071234、0.073740，仍提高 3.52%。
三个阶段合计的稳定策略迭代平均 0.8422s、P95 为 0.9470s，采集/世界模型/策略与 critic 更新的
平均耗时分别为 0.2854s、0.3137s、0.2431s。统计范围和逐次记录见 `training_report/summary.json`
以及各运行目录的 `metrics.csv`。

相同完整评估协议下，平均归一化回报 **0.755268 → 0.778484**，但完成率 **99.5949% → 99.2169%**，
失败 **15 → 29 条**。7 条旧失败恢复，21 条新失败，8 条持续失败；2696 条动作回报提高，1007 条
下降。评估循环耗时 619.76s，不含初始化。详见 `logs/supermimic/evaluation_6000.json` 和
`logs/supermimic/comparison_4000_6000.json`。目前只有三个完整评估点，且训练 reward 仍在变化，
尚不符合预先记录的收敛判据。

原模型部署套件完成 **6/8**，walk 在 4.672s 触发高度阈值（根高度低于参考 0.25070m）；kneel
在 3.260s 触发倾斜阈值（投影重力 z 差 0.80064）。run 样本根位置 RMSE 从 3.310m 降到 1.692m，
但其关节 RMSE 略有上升。不能将平均回报提高概括成所有部署指标都改善。
部署报告中的模型和 C++ 可执行文件 SHA256 与第 4000 次参数对照的原模型基线一致，正式比较没有
换用改善完成率的参数变体。详见 `logs/supermimic/deployment_comparison_4000_6000.json`。

此后从 6000 次 checkpoint 继续到 8000 次。恰逢 ToDesk 远程桌面开始使用 GPU，旧调度器将其当作
其他训练任务而等待。已在无训练/评估子进程的阶段边界替换调度器：显式许可已核实的桌面进程，
按 PID、启动时间和命令核对身份，并要求 GPU 阶段开始前至少有 18GiB 空闲显存；未知进程和 PID
复用仍会阻止启动。没有关闭远程连接。切换前后训练源码/动作清单指纹一致，并保留全部三个评估点。
证据见 `logs/supermimic/experiment_handoff_6000.json`；资源守卫的 6 项单元测试通过。

另提供可选 `--align_heading` 导出配置，用于常规启动时将参考 yaw 对齐到当前机器人，保留此后的
参考转向。参考目标编码对全局 yaw 不变，只需对本体观测中的参考相对姿态应用这个固定旋转。
包含 3 次 reset、额外 0.7rad 初始航向偏移的 32 帧 Python/C++ 对照通过，动作最大绝对误差约
`1.29e-5`；未对齐模式的同一训练权重误差约 `1.67e-6`。参考初始化与航向对齐是不同评估协议，
记录中分别标明；不会通过移动实际机器人去对齐参考。

### 第 8000 次迭代的完整评估（2026-10-23）

第四阶段正常结束，累计 82,968,576 个环境 transition，该阶段学习循环耗时 1709.34s。
第 6001–7000 次和 7001–8000 次单步 reward 均值为 0.075226、0.076251，仍提高 1.36%。
本阶段稳定策略迭代平均 0.8473s、P95 为 0.9279s；四阶段合计平均 0.8436s、P95 为 0.9443s。
本阶段采集/世界模型/策略与 critic 更新分别平均 0.2898s、0.3152s、0.2422s。

四个已完成阶段另有 652 个整卡 GPU 样本，采样间隔约 10s：平均利用率 61.4%、平均 GPU 功耗
229.7W，采样显存最高 18,348MiB（约 17.9GiB），采样温度最高 66℃。窗口从各 run 写入配置到
写入 completion，包含 replay 预填充和导出，不包含更早的环境初始化；首阶段窗口起始约 371s
没有采样。整卡数值包含桌面进程，采样最大值也不等于连续峰值，功耗不代表整机。逐阶段覆盖范围和
统计见 `logs/supermimic/training_report/gpu_summary_8000.json`，原始 GPU CSV 持续追加。

固定全库评估的平均归一化回报 **0.778484 → 0.800074**，完成率 **99.2169% → 99.6219%**，
失败 **29 → 14 条**。20 条旧失败恢复，5 条新增失败，9 条持续失败；2616 条动作回报提高，
1087 条下降。评估循环耗时 627.75s，不含初始化。逐动作记录见
`logs/supermimic/comparison_6000_8000.json` 及 CSV，原报告为 `evaluation_8000.json`。

原模型部署套件仍完成 **6/8**：walk 恢复完成，全程关节 RMSE 为 0.1459rad；kneel 在 2.860s
触发倾斜阈值（投影重力 z 差 0.80372），stress_2 在 4.042s 新触发高度阈值（低于参考 0.25346m）。
两次比较的动作、初始化、物理模型和 C++ 可执行文件一致。run 的全程根位置 RMSE 从 1.692m 降到
1.586m，但仍存在明显轨迹误差；部署指标没有随训练回报单调改善。失败样本的根位置 RMSE 只覆盖
各自失败前的不同时间范围，不用它宣称整段轨迹改善。详见 `deployment_comparison_6000_8000.json`。

同一权重的这 8 条动作在训练仿真中均完整结束，但单动作归一化回报范围仍为 0.3714–0.9114，
完成不等于高精度跟踪。训练完整评估每个 50Hz 控制步检查失败，正式 C++ 部署报告检查 500Hz
轨迹；将已有 C++ 轨迹另按 50Hz 取样后，kneel 和 stress_2 仍分别在 2.860s、4.060s 失败。
因此这两例不是仅在 500Hz 检查下短暂越界。该辅助检查不替换正式部署结果，也未隔离模型、摩擦
和接触差异的因果作用。逐动作数据见 `logs/supermimic/deployment_training_comparison_8000.json`。
`logs/supermimic/deployment_kneel_replay_8000.gif` 展示该阶段 kneel 的已记录部署轨迹，灰色虚线为
参考、蓝色为实际状态 FK；两者共用世界坐标。末帧已倒地，与 2.860s 的倾斜失败记录一致。

目前已有四个完整评估点，但回报跨度为 0.12985、完成率跨度为 0.01485，训练窗口 reward 变化也
仍超过 1%，因此尚未达到既定收敛判据。0.8 质量参考值已达到，不构成收敛证据。调度器已从该
checkpoint 继续到 10000 次，训练算法及评估协议保持不变。更新后的四阶段趋势图见
`logs/supermimic/training_report/evaluation_progress.png`，逐阶段数据保存在同名 JSON。

### 第 10000 次迭代的完整评估（2026-10-23）

第五阶段正常结束，累计 103,710,720 个环境 transition，该阶段学习循环耗时 1710.33s。
第 8001–9000 次和 9001–10000 次单步 reward 均值为 0.077418、0.078653，提高 1.59%。
本阶段稳定迭代平均 0.8480s、P95 为 0.9292s；五阶段合计平均 0.8445s、P95 为 0.9412s。
本阶段采集/世界模型/策略与 critic 更新分别平均 0.2877s、0.3186s、0.2416s；本阶段数值日志
未出现 NaN/Inf。

固定全库评估平均归一化回报 **0.800074 → 0.803736**，但失败 **14 → 24 条**，完成率为 99.3519%。
6 条旧失败恢复，16 条新增失败，8 条持续失败；2045 条动作回报提高，1658 条下降。评估循环耗时
634.72s，不含初始化。详见 `evaluation_10000.json` 与 `comparison_8000_10000.json`/CSV。
新增加的 `scripts/supermimic/compare_evaluations.py` 用历史 6000→8000 报告重算后，与原汇总字段
及全部 3703 条 CSV 记录完全一致；此次 8000→10000 的对比使用同一命令生成。

原模型固定部署套件 **6/8 → 8/8**，kneel 和 stress_2 均通过既定完成判据；模型与 C++ 可执行文件
SHA256、动作和评估协议与上一阶段一致。run 的全程根位置 RMSE 从 1.586m 降到 0.622m，关节
RMSE 却从 0.3047rad 升到 0.3237rad；walk 的两个误差也增大，不能说所有跟踪指标都改善。
逐动作对比见 `logs/supermimic/deployment_comparison_8000_10000.json`。

**完成判据不约束平面位置误差，也不是姿态精度标准。** kneel 的部署全程根位置 RMSE 仍为
0.628m，关节 RMSE 为 0.2681rad，末帧根姿态误差为 1.678rad（包含航向）。该动作部署全程的
最大高度误差为 0.1272m、最大投影重力 z 差为 0.3788，均低于 0.25m/0.8 的硬终止阈值；
同一动作在训练仿真中却于第 185 帧失败，归一化回报为 0.6151。两套物理模型下的结果应分别报告，
此次 8/8 不能被解释为训练库的部署验证全通过或已经高精度跟踪。
`deployment_training_comparison_10000.json` 保存这些核对结果，
`deployment_kneel_replay_8000_10000.gif` 展示同一世界坐标下的两次已有部署轨迹。

两条评估路径的数值精度也不同：全库评估沿用 checkpoint 的 BF16 策略 MLP 配置；导出时关闭
autocast，部署 ONNX 的输入、输出和全部 24 个初始化张量均为 FLOAT，图中无 BF16 Cast。
既有 Python/C++ 数值对照检验的是 FP32 路径，并未隔离 BF16/FP32 对完整轨迹的影响，因此也不能
把两个仿真器的结果差异全部归因于物理参数。核对记录见 `evaluation_deployment_precision_10000.json`。
这一记录补充不改变各阶段全库评估的配置或收敛判据。

最近四个完整评估点的回报跨度仍为 0.04847；完成率跨度 0.00405 已满足该项稳定条件，但训练
reward 窗口仍变化 1.59%。收敛判断仍为 false，已从该 checkpoint 继续到 12000 次。训练算法和
完整评估协议保持不变，趋势图已更新到五个已完成阶段。

### 第 12000 次迭代的完整评估（2026-10-23）

第六阶段正常结束，累计 124,452,864 个环境 transition，该阶段学习循环耗时 1727.45s。
第 10001–11000 次和 11001–12000 次单步 reward 均值为 0.078987、0.079886，提高 1.14%。
本阶段稳定迭代平均 0.8564s、P95 为 0.9367s；六阶段合计平均 0.8466s、P95 为 0.9399s。
本阶段采集/世界模型/策略与 critic 更新分别平均 0.2927s、0.3210s、0.2428s，数值日志无 NaN/Inf。

从该 checkpoint 的累计 sampler `visits` 核对采集覆盖：3703/3703 条动作、35914/35914 个
一秒时间段均有记录，最少时间段记录了 39 个控制步，共记录 119,891,433 个已结算回报的控制步。
计数从零开始并在恢复训练时保留；尚未结算的 episode（含阶段恢复时丢弃的缓冲）不在其中。
这是采集时间段覆盖统计，逐帧唯一覆盖和优化器 minibatch 覆盖没有单独记录。路径和帧数已与
完整评估清单逐项核对，结果见 `training_report/sampling_coverage_12000.json` 及逐动作 CSV。

固定全库评估平均归一化回报 **0.803736 → 0.806496**，失败 **24 → 29 条**，完成率为 99.2169%。
14 条旧失败恢复，19 条新增失败，10 条持续失败；2039 条动作回报提高，1664 条下降。评估循环
耗时 625.42s，不含初始化。详见 `evaluation_12000.json` 与 `comparison_10000_12000.json`/CSV。

原模型固定部署套件仍为 **8/8 通过完成判据**。模型与 C++ 可执行文件 SHA256、动作、初始化和
评估协议与上一阶段一致。walk 的全程根位置 RMSE 从 0.285m 降到 0.104m，kneel 从 0.628m
降到 0.313m；run 却从 0.622m 增到 0.919m，stress_2 从 0.710m 增到 0.741m。
本机 C++ 策略推理的逐动作平均耗时约 1.74–1.85ms。这些是同一固定诊断套件的部署仿真结果，
不代表全部 3703 条动作的部署精度。逐动作记录见 `deployment_comparison_10000_12000.json`。
此次相同 8 条动作在训练仿真中也均完成，核对见 `deployment_training_comparison_12000.json`。

最近四个完整评估点的回报跨度为 0.02801，完成率跨度为 0.00405；训练窗口变化仍为 1.14%。
回报跨度和训练窗口两项仍未满足预设判据，已继续到 14000 次。算法与全库评估协议保持不变，
趋势图已更新到六个已完成阶段。

### 第 14000 次迭代的完整评估（2026-10-23）

第七阶段正常结束，累计 145,195,008 个环境 transition，阶段学习循环耗时 1724.69s。
第 12001–13000 次和 13001–14000 次单步 reward 均值为 0.080492、0.080867，变化 0.466%，
满足训练窗口稳定条件。本阶段稳定迭代平均 0.8550s、P95 为 0.9358s；七阶段合计平均
0.8478s、P95 为 0.9387s。采集/世界模型/策略与 critic 更新分别平均 0.2908s、0.3214s、
0.2428s，2000 次迭代完整且数值日志无 NaN/Inf，记录见 `training_window_14000.json`。

固定全库评估回报 **0.806496 → 0.827225**，成功 **3685/3703**，失败 **29 → 18 条**。
17 条旧失败恢复、6 条新增失败、12 条持续失败；2617 条动作回报提高、1086 条下降。
评估循环耗时 614.21s，不含初始化。动作清单、seed 和协议与上一阶段完全一致，记录见
`evaluation_14000.json` 和 `comparison_12000_14000.json`/CSV。

原模型固定部署套件却从 **8/8 降为 6/8**：kneel 在 3.134s 触发倾斜阈值（投影重力 z 差
0.80626，高度误差 −0.07766m），stress_2 在 4.828s 触发高度阈值（−0.25104m，倾斜差
0.09044）。将已有 C++ 轨迹按 50Hz 抽取，仍分别在 3.14s、4.84s 失败；这不是仅在 500Hz
检查中出现的瞬时越界。同一 checkpoint 在训练仿真中完成这 8 条动作，物理/接触配置及
BF16/FP32 路径差异的影响仍未被独立隔离。模型、C++ 可执行文件 SHA256 和正式部署协议与
12000 次一致，记录见 `deployment_comparison_12000_14000.json` 与
`deployment_training_comparison_14000.json`。

walk 的全程根位置 RMSE 从 0.104m 增到 0.210m，run 从 0.919m 降到 0.905m，turn 从
0.177m 降到 0.159m；部署精度没有随全库回报单调改善。失败动作的 RMSE 只计首次失败前，
不能将较短区间的数值下降当作全程改善。C++ 策略的逐动作平均推理耗时约 1.75–1.88ms。
14000 次权重的 32 帧/3 次 reset FP32 Python–C++ 对照通过，观测/动作/目标最大绝对误差
分别为 1.91e-6、1.91e-6、7.58e-7。部署日志只检出已有的 OpenGL context 警告，未检出
NaN 或数值不稳定警告，控制器 fault_rows 均为 0。

最近四次完整评估的回报跨度仍为 **0.02715 > 0.01**，虽训练窗口和成功率已经稳定，整体判据
仍为 false，监督程序已继续到 16000 次。算法、数据、评估协议和阈值保持不变。
此次回报上升意味着 16000、18000 次的四点评估窗口仍将包含跨度超过 0.01 的已有数据；
仅按这项必要条件，最早在 20000 次完整评估后才可能判定平台，并不保证届时一定收敛。
`training_report/evaluation_progress.png` 已更新到七个完成阶段；
`training_report/deployment_paths_14000.png` 展示全部 8 条原始 C++ 轨迹，红色为首次失败后的
部分。这些图来自已有记录；可用 `scripts/supermimic/plot_deploy_paths.py` 重绘轨迹图。

### 第 14000 次部署失败的参数对照（2026-10-23）

对 kneel、stress_2 分别在独立模型副本上执行原模型重复、转子惯量对齐、摩擦设为 1、二者同时
对齐和额外关节阻尼清零，共 10 次 C++ 仿真。两次原模型重复均精确复现原先失败时刻和误差；
权重、增益、初始化、控制周期及未测试物理参数固定，原资产与正式套件保持不变。

kneel 在原模型中 3.134s 失败；仅改惯量或摩擦分别延后到 3.980s、3.996s，但仍失败。
同时对齐二者或清零额外阻尼后能完成，全程根位置 RMSE 分别为 0.163m、0.189m。
stress_2 原模型在 4.828s 失败，四种修改均能完成，完整根位置 RMSE 为 0.366–0.475m。
这说明两条回归动作对部署动力学参数敏感；不是完整训练物理模型等价性验证，也不证明变体在
全部动作上更优。各运行的权重和 C++ 二进制哈希保持一致，记录见
`deployment_diagnostics_14000.json` 与 `deploy_ablation_{kneel,stress_2}_14000/summary.json`。
正式 14000 次部署结果仍记为原模型 **6/8**；这些副本实验不改变正在进行的训练。

### 第 16000 次迭代的完整评估（2026-10-23）

第八阶段正常结束，累计 165,937,152 个环境 transition，阶段学习循环耗时 1717.80s。
第 14001–15000 次和 15001–16000 次单步 reward 均值为 0.081544、0.081828，变化 0.348%。
本阶段稳定迭代平均 0.8517s、P95 为 0.9320s；八阶段合计平均 0.8483s、P95 为 0.9381s。
采集/世界模型/策略与 critic 更新分别平均 0.2902s、0.3189s、0.2427s，迭代完整，数值日志无
NaN/Inf。阶段记录见 `training_window_16000.json`。硬件和主要依赖版本补充在
`training_report/runtime_versions.json`：Core Ultra 7 265K、20 个可见逻辑处理器、RTX 4090。

固定全库评估回报 **0.827225 → 0.823880**，成功 **3680/3703**，失败 **18 → 23 条**。
9 条旧失败恢复、14 条新增失败、9 条持续失败；1782 条动作回报提高、1921 条下降。
评估循环耗时 621.67s，不含初始化。动作清单、seed 和协议保持一致，记录见
`evaluation_16000.json` 与 `comparison_14000_16000.json`/CSV。

原模型固定部署套件从 **6/8 提高到 7/8**，stress_2 恢复完成，kneel 仍在 3.414s 触发倾斜
阈值（投影重力 z 差 0.80124，高度误差 −0.16627m）。按 50Hz 抽取同一轨迹仍在 3.42s
失败。此次训练仿真中的同一 kneel 也在第 162 帧失败，归一化回报 0.50476；不能把该动作的
问题仅归因于部署迁移。两侧固定 8 动作均为 7/8，记录见 `deployment_training_comparison_16000.json`。

run 的完整根位置 RMSE 从 0.905m 降到 0.331m，但 walk 从 0.210m 增到 0.275m、dance 从
0.229m 增到 0.340m、turn 从 0.159m 增到 0.217m，精度仍非单调改善。C++ 策略逐动作平均
推理耗时为 1.74–1.83ms。物理模型、C++ 二进制哈希和正式部署协议与上一阶段一致，控制器
fault_rows 均为 0，日志只检出已有的 OpenGL context 警告。逐动作对照见
`deployment_comparison_14000_16000.json`，轨迹图见 `training_report/deployment_paths_16000.png`。

四点评估回报跨度仍为 **0.02349 > 0.01**，成功率跨度为 0.00297，训练窗口变化为 0.348%。
整体判据仍为 false，监督程序已继续到 18000 次；训练代码、配置和收敛标准未变。
`training_report/evaluation_progress.png` 已更新到八个完成阶段。

### 第 18000 次迭代的完整评估（2026-10-23）

第九阶段正常结束，累计 186,679,296 个环境 transition，阶段学习循环耗时 1712.36s。
第 16001–17000 次和 17001–18000 次单步 reward 均值为 0.082286、0.082527，变化 0.293%。
本阶段稳定迭代平均 0.8491s、P95 为 0.9250s；九阶段合计平均 0.8484s、P95 为 0.9367s。
采集/世界模型/策略与 critic 更新分别平均 0.2888s、0.3186s、0.2416s，2000 次迭代完整，
数值日志无 NaN/Inf，记录见 `training_window_18000.json`。

固定全库评估回报 **0.823880 → 0.818918**，成功 **3686/3703**，失败 **23 → 17 条**。
15 条旧失败恢复、9 条新增失败、8 条持续失败；1636 条动作回报提高、2067 条下降。
评估循环耗时 619.60s，不含初始化。动作清单、seed 和协议保持一致，记录见
`evaluation_18000.json` 与 `comparison_16000_18000.json`/CSV。完整回报已连续两次小幅下降，
不能将训练采样奖励上升解释为全库跟踪精度持续改善。

原模型固定部署套件仍为 **7/8**，但失败动作改变：kneel 恢复完成，stress_2 在 4.440s
触发高度阈值（高度误差 −0.25138m，投影重力 z 差 0.16530）。按 50Hz 抽取同一轨迹，
仍在 4.440s 失败。同一 checkpoint 在训练仿真中完成固定 8 条动作，结果见
`deployment_training_comparison_18000.json`。

完整动作中，jump 根位置 RMSE 从 0.114m 降到 0.071m；run 从 0.331m 增到 0.497m、walk
从 0.275m 增到 0.368m、dance 从 0.340m 增到 0.478m。恢复完成的 kneel 全程根位置 RMSE
为 0.152m；上一阶段只在失败前计量，不能直接按两个数值断言全程改善。C++ 策略逐动作平均
推理耗时约 1.77–2.09ms。物理模型、C++ 二进制哈希及正式部署协议保持一致，fault_rows 均为
0；日志只检出已有 OpenGL context 警告。详见 `deployment_comparison_16000_18000.json`
与 `training_report/deployment_paths_18000.png`。

四点评估回报跨度仍为 **0.02073 > 0.01**，成功率跨度为 0.00324，训练窗口变化为 0.293%。
整体判据仍为 false，监督程序已继续到 20000 次，训练配置和收敛标准未变。
`training_report/evaluation_progress.png` 已更新到九个完成阶段。

### 第 20000 次迭代的完整评估（2026-10-23）

第十阶段正常结束，累计 207,421,440 个环境 transition，阶段 `Runner.learn` 耗时 1723.07s。
该计时包括 replay 预填充、编译、学习更新、保存和最终导出，不含环境初始化与独立评估。
第 18001–19000 次和 19001–20000 次单步 reward 均值为 0.082745、0.083180，变化 0.526%。
本阶段稳定迭代平均 0.8543s、P95 为 0.9336s；十阶段合计平均 0.8490s、P95 为 0.9363s。
本阶段采集/世界模型/策略与 critic 更新分别平均 0.2907s、0.3207s、0.2430s；2000 次迭代
完整，所有数值日志有限。记录见 `training_window_20000.json`。

固定全库评估回报 **0.818918 → 0.802086**，成功 **3687/3703**，失败 **17 → 16 条**。
9 条旧失败恢复、8 条新增失败、8 条持续失败；1321 条动作回报提高、2382 条下降。
评估循环耗时 625.85s，不含初始化。动作清单、seed 和协议一致，详见 `evaluation_20000.json`
与 `comparison_18000_20000.json`/CSV。两次均完成的 3678 条动作，平均回报从 0.821542 降到
0.804756，对全库均值变化的贡献为 −0.016673；全库实际变化为 −0.016832。因此此次下降主要
发生在仍能完成的动作中，不能以失败数减少来描述为精度提升。分组拆解见
`evaluation_regression_18000_20000.json`；这是描述性统计，没有隔离具体退步原因。
同一报告按时长拆分了两次均完成的动作：2–5s 的 817 条平均下降 0.01152，5–10s 的 2117 条
下降 0.01710，10–30s 的 629 条下降 0.02084，30s 及以上的 98 条下降 0.03031。各组动作内容
也不同，不能将这种关联直接归因于训练的 10s episode 截断或累积漂移。
各阶段末尾 1000 次训练窗口的诊断均值见 `learning_diagnostics_20000.json`。14000→20000 次期间，
世界模型 loss 从 0.07654 降到 0.06198，critic loss 约为 0.165，学习率连续变化，没有阶段重启。
这些 loss 来自不断变化的 replay/采样分布，下降不等于固定数据集上的模型精度提高；actor loss
包含想象奖励和 critic bootstrap，也不能用来替代实测回报。当前证据不足以确定全库回报退步的原因。

原模型固定部署套件仍为 **7/8**：stress_2 恢复完成；kneel 在 3.910s 触发高度阈值，
高度误差为 **+0.25084m**、投影重力 z 差 0.01649，并非该动作此前的倾斜失败。
按 50Hz 抽取同一轨迹在 3.920s 失败。同一 checkpoint 在训练仿真中完成固定 8 条动作，
kneel 归一化回报 0.651148。详见 `deployment_training_comparison_20000.json`。

完整动作中，dance 根位置 RMSE 从 0.478m 降到 0.187m，stress_1 从 0.870m 降到 0.650m；
walk 从 0.368m 增到 0.388m、run 从 0.497m 增到 0.578m、jump 从 0.071m 增到 0.244m。
恢复完成的 stress_2 全程根位置 RMSE 为 0.315m；kneel 的 0.418m 只统计到首次失败，不能
与上一阶段全程误差直接等量比较。C++ 策略逐动作平均推理耗时约 1.80–1.86ms，fault_rows
均为 0。物理模型、C++ 二进制哈希与正式部署协议保持一致，日志只检出已有 OpenGL context
警告。详见 `deployment_comparison_18000_20000.json` 与 `training_report/deployment_paths_20000.png`。

四点评估回报跨度为 **0.02514 > 0.01**，成功率跨度为 0.00189，训练窗口变化为 0.526%；
整体判据仍为 false，监督程序已继续到 22000 次。训练配置和收敛标准保持不变。
18000 与 20000 次评估之间的差值本身已超过 0.01，按固定四点窗口，最早在 26000 次完整
评估后才可能满足回报平台条件，并不保证届时一定满足。趋势图已更新到十个完成阶段。

### 长动作部署补充对照（14000/20000 次权重，2026-10-23）

为检查较长动作的部署行为，从完整动作清单中筛出 101 条时长至少 30s 的动作，按路径排序后用
Python `Random(42).sample(..., 2)` 无放回抽取两条，不按回报或完成状态筛选。固定清单保存在
`deployment_long_suite.json`；两版权重各运行两条完整动作，原部署物理模型、C++ 二进制、PD、
参考初始化和无航向对齐协议保持一致。与同版权重正式部署套件的模型/二进制/ONNX 哈希一致。
这是单独诊断，**不合并或替换固定 8 动作基准**。

- `long_1`：`big_light_one_hand_hold_long_R_001__A509.npz`，34.34s。两版权重均完成，
  全程根位置 RMSE 从 0.04023m 增到 0.05746m，关节 RMSE 从 0.14536rad 增到 0.17474rad。
  同一动作在训练仿真中也均完成，归一化回报从 0.92268 变为 0.92512。
- `long_2`：`dancecards1_CD_injured_L_leg_001__A006.npz`，180.12s。14000 次权重在
  29.946s 触发高度失败（高度误差 −0.25251m、投影重力 z 差 0.33620）；20000 次权重完整
  完成。同样截至 29.946s 的区间，根位置 RMSE 从 1.15194m 降到 0.93369m。20000 次权重的
  **全程**根位置 RMSE 仍有 0.81628m、关节 RMSE 为 0.20382rad；通过高度/倾斜条件不等于
  精确的平面轨迹跟踪。训练仿真中两版权重均完成该动作，回报从 0.80262 变为 0.80595。

这两条动作显示不同变化，不能将全库平均退步解释为每条长动作都退步，也不能凭 2 条诊断推广到
全部长动作。四次仿真均保存了完整 500Hz 轨迹，fault_rows 为 0；失败之后的轨迹仅作诊断，不计为
成功跟踪。BF16/FP32 与训练/部署物理差异仍未分别隔离。

数据见 `deployment_long_comparison_14000_20000.json`、`deploy_long_14000/` 和 `deploy_long_20000/`。
图为 `training_report/deployment_long_14000_20000.png`，虚线表示首次失败之后；绘图按每 10 点
抽取一条，失败判断使用全部 500Hz 样本。复核脚本保存在
`training_report/analyze_long_14000_20000.py`，只读取已有轨迹，不重新仿真。

### 第 22000 次迭代的完整评估（2026-10-23）

第十一阶段正常结束，累计 228,163,584 个环境 transition，阶段 `Runner.learn` 耗时 1725.89s。
第 20001–21000 次和 21001–22000 次单步 reward 均值为 0.083263、0.083249，变化 0.017%。
本阶段稳定迭代平均 0.8557s、P95 为 0.9361s；十一阶段合计平均 0.8496s、P95 为 0.9363s。
本阶段采集/世界模型/策略与 critic 更新分别平均 0.2902s、0.3220s、0.2435s；2000 次迭代
完整，所有数值日志有限。记录见 `training_window_22000.json`。

固定全库评估回报 **0.802086 → 0.813908**，但成功数从 3687 降到 **3654/3703**，
失败数从 **16 增到 49 条**。8 条旧失败恢复、41 条新增失败、8 条持续失败；2255 条动作
回报提高、1448 条下降。评估循环耗时 614.97s，不含初始化；动作清单、seed 和协议一致。
详见 `evaluation_22000.json` 与 `comparison_20000_22000.json`/CSV。平均回报与完成率变化
方向不同，不能仅根据回报回升断言策略全面改善。

原模型固定部署套件仍为 **7/8**。kneel 在 3.988s 触发倾斜阈值，投影重力 z 差 0.80436、
高度误差 −0.03443m；此前 20000 次权重在该动作上触发的是高度阈值。按 50Hz 抽取轨迹，
此次在 4.000s 失败。同一动作在训练仿真中也于第 171 帧失败，归一化回报 0.61068；两侧
固定 8 条动作均完成 7 条。详见 `deployment_training_comparison_22000.json`。

完整动作中，walk 根位置 RMSE 从 0.388m 降到 0.364m，run 从 0.578m 降到 0.398m，
jump 从 0.244m 降到 0.076m；dance 从 0.187m 增到 0.261m，turn 从 0.308m 增到 0.402m，
stress_2 从 0.315m 增到 0.346m。kneel 的 0.356m 只覆盖首次失败之前，不能与其他存活时长
直接比较。C++ 策略逐动作平均推理耗时约 1.76–1.82ms，fault_rows 均为 0。物理模型、C++
二进制哈希和正式部署协议保持一致；日志只检出已有 OpenGL context 警告。详见
`deployment_comparison_20000_22000.json` 与 `training_report/deployment_paths_22000.png`。

四点评估回报跨度为 **0.02179 > 0.01**，成功率跨度为 0.00891，训练窗口变化为 0.017%；
整体判据仍为 false，监督程序已继续到 24000 次，训练配置和收敛标准不变。20000 与 22000
两次评估的回报差为 0.01182，仍大于 0.01，因此按固定四点窗口，最早在 28000 次完整评估后
才可能满足回报平台条件；这不是届时一定收敛的保证。趋势图已更新到十一个完成阶段。

### 第 24000–28000 次阶段与退步检查（2026-10-23）

监督程序连续完成了三个阶段。各阶段均有完整的 2000 次数值日志，未检出 NaN/Inf，训练配置和
机器人契约不变。十四个已完成阶段的稳定策略迭代合计平均 0.8497s、P95 为 0.9346s。
逐阶段日志与窗口统计分别保存为 `training_window_24000.json`、`training_window_26000.json`
和 `training_window_28000.json`。三个阶段的具体结果如下。

- **24000 次**：累计 248,905,728 个环境 transition，阶段 `Runner.learn` 耗时 1717.56s。
  两个末尾窗口 reward 为 0.083461、0.083624，变化 0.194%；稳定迭代平均 0.8516s、P95 0.9312s。
  全库回报从 0.813908 降到 **0.800578**，完成 **3653/3703**、失败 **50 条**；36 条旧失败
  恢复、37 条新增失败、13 条持续失败。评估循环耗时 634.48s。C++ 固定套件 **7/8**，stress_2
  在 4.272s 触发高度阈值（高度误差 −0.25118m、倾斜指标 0.37001）；50Hz 抽样在 4.280s
  失败，同一权重在训练仿真中完成固定 8 条动作。walk 全程根位置 RMSE 增至 0.785m。
- **26000 次**：累计 269,647,872 个 transition，阶段学习耗时 1712.01s。末尾窗口 reward
  为 0.083663、0.083560，变化 0.124%；稳定迭代平均 0.8488s、P95 0.9287s。全库回报降至
  **0.752484**，完成 **3551/3703**、失败 **152 条**；35 条旧失败恢复、137 条新增失败、
  15 条持续失败。评估循环耗时 623.89s。C++ 固定套件 **7/8**，kneel 在 3.328s 触发倾斜
  阈值（倾斜指标 0.80752、高度误差 −0.19703m），50Hz 抽样在 3.340s 失败；训练仿真中的
  同一 kneel 也在第 156 帧失败。完整动作 run、jump、stress_2 根位置 RMSE 分别为
  0.823m、0.566m、1.051m，不能将“完成”视为精确跟踪。
- **28000 次**：累计 290,390,016 个 transition，阶段学习耗时 1712.71s。末尾窗口 reward
  为 0.083917、0.083882，变化 0.0416%；稳定迭代平均 0.8490s、P95 0.9257s。全库回报降至
  **0.710457**，完成 **3548/3703**、失败 **155 条**；128 条旧失败恢复、131 条新增失败、
  24 条持续失败。评估循环耗时 629.10s。C++ 固定套件此次 **8/8**，但完整动作 run、jump
  的根位置 RMSE 分别为 **1.201m、0.699m**；同一固定套件在训练仿真中为 7/8。完成率和
  轨迹精度仍需分别报告，不能以 8/8 覆盖全库和位置误差的退步。

上述 C++ 测试的原物理模型、二进制哈希和测试协议一致，fault_rows 均为 0；仿真日志仅检出
已有的 OpenGL context 警告。相邻阶段的逐动作变化保存在 `comparison_22000_24000.json`/CSV、
`comparison_24000_26000.json`/CSV、`comparison_26000_28000.json`/CSV；部署对应
`deployment_comparison_...json` 和 `deployment_training_comparison_24000/26000/28000.json`。
根轨迹图分别为 `training_report/deployment_paths_24000.png`、`deployment_paths_26000.png`
和 `deployment_paths_28000.png`，总趋势图已更新至十四个完成阶段。

`training_report/interim_audit_28000.json` 核对了 1–28000 次日志连续且有限、全部已完成阶段的
配置/机器人契约相同、冻结源码和数据清单指纹匹配，以及 28000 次 checkpoint 的全部数值状态
有限。它是完整性检查，不构成收敛或跟踪成功证明。

24000→28000 次，全库回报下降 0.09012；两次均完成的 3514 条动作平均回报从 0.806915 降到
0.723636，对全库下降的贡献为 −0.07903，说明下降主要发生在仍能完成的动作中。28000 次的
155 条失败中，14 条在前 2s，103 条在前 10s，52 条在 10s 之后，中位失败时间为 7.38s。
这些分布不能仅归因于初始化或 10s 训练截断，尚不足以确定原因。详见
`evaluation_regression_24000_28000.json`。

28000 次的四点评估回报跨度为 **0.10345**、成功率跨度为 **0.02863**，均超过 0.01；尽管
训练 reward 窗口稳定，整体收敛判据仍为 false，0.8 回报质量参考也未达到。监督程序已启动
目标 30000 次的训练阶段，正式训练与评估配置保持不变。

为单独检查推理精度的影响，已生成 28000 次 checkpoint 的诊断副本，仅将 `amp_dtype` 从
`bf16` 改为 `none`，并逐项核对其余网络、优化器和全部状态相同、原文件哈希未改变。
准备采用同样的 3703 条动作、4096 槽位、seed=42 和完整动作评估协议运行 FP32 对照。
资料保存在 `precision_diagnostic_28000/manifest.json`。`run_diagnostic.py` 已通过只读身份检查，
随后临时挂起本任务的原监督进程，当前 30000 次训练子进程继续运行；训练正常结束后串行执行
诊断，并在 `finally` 中恢复同一监督进程。当前状态见 `precision_diagnostic_28000/execution.json`。
该诊断结果不写入正式收敛清单，也不替换原有 BF16 基准；本节记录时结果尚未产生。

### 连续实验与收敛判据

`scripts/supermimic/experiment.py` 接管已启动阶段之后的串行实验：等待当前训练退出并验证完整
checkpoint，然后依次运行全库评估、固定 8 动作部署测试和训练计时汇总，再恢复训练 2000 次。
实验状态、当前子进程和每个阶段的日志路径保存在
`logs/supermimic/experiment_bones_v2_shared/state.json`（此前实例的状态保留在
`experiment_bones_v2/state.json`，已标记为被替换）。它在启动 GPU 阶段前检查是否有其他计算进程占用，
并在源码、动作清单/文件元数据改变、磁盘空间不足或任一阶段失败时停止，交由检查处理。
同一实验使用文件锁，避免重复接管；不要在已有实验运行时再启动第二个训练入口。
`--shared_gpu_pid` 只放行显式指定且身份未改变的进程，仍受 `--gpu_min_free_mib` 显存余量约束。
`--initial_evaluation` 可以重复提供，以保留已有完整评估历史。`--resume_completed_stage` 与
`--existing_pid` 二选一：前者必须验证当前阶段训练、全库评估及固定部署套件均完整结束，后者等待
一个已经运行的训练进程；二者都不会因观察超时而重复启动训练。

固定评估协议保持 4096 个槽位、seed=42、3703 条完整动作、首帧初始化、无传感器噪声、摩擦 1、
无 10s 时间截断。已增加可选长度分桶评估，但此次连续实验不切换分桶或槽位数。
数值稳定需要同时满足：

- 至少 5000 次策略更新（不计前 500 次世界模型预热）。
- 连续 4 个完整评估点，间隔 2000 次；4 点的平均归一化回报最大值与最小值之差不超过 0.01，
  完成率的跨度也不超过 0.01。只检查相邻差值会漏掉持续缓慢上升，因此使用整个窗口的跨度。
- 最近两个连续、完整的 1000 次训练窗口，原始单步 reward 均值的相对变化不超过 1%。

这些判据仅判断统计平台期。出现平台期后脚本以 `plateau_requires_review` 结束，仍需检查部署误差、
失败动作和最终实验记录；不会自动把用户目标标为完成。协议中的 0.8 回报是质量检查参考值，
不是论文复现证据，也不是收敛停止条件。到达配置的迭代上限也只触发检查，不算收敛。

每次恢复都保留网络、优化器、归一化和采样器统计，但重新填充 replay、重新初始化仿真 episode，
因此分阶段实验不是不中断训练的逐位等价重放。汇总计时分别记录初次编译和稳定运行，稳定统计按
每个 run 的每个 phase 去掉最初 5 次。新增的收敛单元测试覆盖缓慢漂移、缺失迭代、NaN、早期平台
以及低质量平台与训练成功的区别。
汇总还按预热/策略阶段记录采集 transition、物理失败次数、episode 结束次数和按结束次数加权的
平均 episode 长度。计数排除 replay 预填充；已核对前 4000 次记录的 40,960,000 个 transition
与累计仿真计数减去两次预填充完全一致。训练中的随机起点、噪声、困难采样和时间截断不同于完整
评估，因此训练 episode 失败比例不能当作全库评估失败率。

`scripts/supermimic/plot_progress.py` 将已完成阶段的全库回报、失败动作数、固定部署套件完成数和
平均/P95 迭代时间绘制到 `training_report/evaluation_progress.png`，并保存对应 JSON。它核对动作
清单、评估协议和 checkpoint；只在该阶段的部署套件也完整结束后更新，不将训练中的阶段计入。
复用已有记录生成趋势图：

```bash
python scripts/supermimic/plot_progress.py \
  --manifest logs/supermimic/convergence.json \
  --output logs/supermimic/training_report
```

`compare_evaluations.py` 核对两份完整评估的协议、seed、动作清单和完成/失败状态，保存逐动作
CSV，以及回报增减、新增失败、恢复和持续失败的 JSON。输出使用新的无扩展名路径，例如：

```bash
python scripts/supermimic/compare_evaluations.py \
  logs/supermimic/evaluation_6000.json logs/supermimic/evaluation_8000.json \
  --output logs/supermimic/new_comparison
```

```bash
# 导出部署 bundle；需要常规启动航向对齐时另外添加 --align_heading。
python scripts/supermimic/export_deploy.py \
  --checkpoint /absolute/path/model_final.pt \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --output logs/supermimic/new_deploy_bundle

python scripts/supermimic/validate_deploy.py logs/supermimic/new_deploy_bundle

python scripts/supermimic/evaluate_deploy.py \
  --bundle logs/supermimic/new_deploy_bundle \
  --output logs/supermimic/new_deploy_evaluation --initialization reference

python scripts/supermimic/evaluate_deploy_suite.py \
  --checkpoint /absolute/path/model_final.pt \
  --suite logs/supermimic/deployment_suite.json \
  --output logs/supermimic/new_deploy_suite
```

部署评估按 500Hz 控制反馈检查训练的高度/倾斜阈值，记录完整动作时长、首次失败时间、关节/根位置/
根姿态 RMSE、推理均值和 P95。日志只使用 bundle 内生成的仿真配置，关闭 ROS 发布和外部输入，
不改写用户的默认部署配置。这里未计算可与训练直接比较的部署归一化 reward，也没有实机测试。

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

沿用 GMT A3U 的 29 关节顺序、14 个跟踪刚体、USD、PD 参数和动作缩放。root/anchor 改为
`pelvis_link`。物理步长 0.005s、decimation 4，对应 50Hz 控制。

- 物理状态 71 维：29 维关节位置、29 维关节速度，以及 pelvis 的位置/xyzw 姿态/线速度/角速度
  共 13 维；另附 29 维上一动作，总计 100 维。位置减去环境 origin；**根线速度在 link 原点处**。
  各刚体姿态和速度由 FK 求出，模型不能将身体各段预测成相互脱离的姿态。
- 模型输入去除全局 xy 和 yaw，以局部增量预测下一状态；姿态使用 SO(3) 的三维增量，输出共 70 维。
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
   两项默认关闭；本次实际训练已启用，耗时记录见上文，不宣称达到论文速度。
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

使用现有 `gmt_next` 环境，不需要 `uv sync` 或更新训练依赖。
在仓库根目录执行：

```bash
conda activate gmt_next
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
conda activate gmt_next
# 使用本机已经接受 Omniverse EULA 的环境设置。
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-v0 \
  --motion_file data/bones-seed \
  --num_envs 4096 --viz none --logger tensorboard --run_name bones_retargeted \
  agent.replay_device=gpu agent.compile_kernels=true agent.amp_dtype=bf16
```

若显存不足，可先检查较小配置；它会改变论文批量设置，需在实验记录中标注：

```bash
python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0 --check \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 256 --viz none \
  agent.world_batch_size=128 agent.imagination_batch_size=256
```

可选性能配置也可以先只解析，不启动训练：

```bash
python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0 --check \
  --num_envs 2 agent.replay_device=gpu \
  agent.compile_kernels=true agent.amp_dtype=bf16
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
conda activate gmt_next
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
  --max_iterations 320000 --viz none --logger tensorboard \
  agent.compile_kernels=true agent.amp_dtype=bf16

python scripts/supermimic/play.py \
  --checkpoint /absolute/path/model_final.pt \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 1 --max_steps 1000 --viz newton_gl

# Isaac Sim PhysX 播放：
python scripts/supermimic/play.py \
  --checkpoint /absolute/path/model_final.pt \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 1 --max_steps 1000 --viz kit \
  physics=isaacsim_physx renderer=isaacsim_rtx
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
  --output logs/supermimic/evaluation.json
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
