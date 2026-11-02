# SuperMimic 代码分层与任务参数

本次调整只重构组织方式和参数归属，保留所有现有任务名称、训练入口、默认数值、网络结构和 checkpoint 格式版本。

## 目录职责

路径均相对于 `source/whole_body_tracking/whole_body_tracking/`：

```text
supermimic/
  learning/                世界模型、actor、critic、优化器、replay、采样
    config.py              所有五个任务的 agent 配置
  mdp/                     共享可微状态、FK、奖励、终止、参考动作和深度/地形几何
  task_config/mdp.py       奖励、终止、世界误差、起身与域随机化的参数及默认值
  runner.py                采集、训练阶段调度、日志、恢复和保存
  gmt_runner.py            GMT 域随机化与恢复任务的训练生命周期适配
  depth_runner.py          深度任务的训练生命周期适配
  exporter.py              平地 full / encoder / decoder 导出
  depth_exporter.py        深度任务的完整与拆分导出
  protocol.py              任务协议选择、物理参数快照和资产兼容校验
  metrics.py               指标名称与纯 Python 收敛检查
  diagnostics.py           控制台排版与动作统计
  scene_terrain.py         IsaacLab 场景网格的射线采样适配
  ...                      运行协议、日志工具、物理后端适配和旧路径兼容入口
tasks/supermimic/
  __init__.py              原有五个 Gym 任务注册
  *_env_cfg.py             机器人、场景、事件、任务变体和 env.mdp 配置实例
  *_env.py                 IsaacLab 环境生命周期
  *mdp.py                  仿真状态读取、奖励捕获、终止原因记录和随机化适配
robots/a3u_names.py        仿真与离线 FK 共用的纯数据关节/身体名称
```

`learning` 使用共享数学和任务参数，不导入 `tasks`。`mdp` 不导入学习算法或 IsaacLab 环境；参数 schema 同样不依赖 IsaacLab。项目顶层 `whole_body_tracking.__init__` 原有的 Gym 自动注册行为仍然保留，因此直接导入整个扩展仍会注册任务；这不表示共享数学层依赖任务注册。

`supermimic/algorithm.py`、`state.py`、`gmt_state.py` 等原路径是兼容入口，指向新目录里的同一个模块对象。旧 import、类的 pickle 路径和已有 Gym agent entry point 继续有效。新功能应添加在新目录，不在兼容文件中复制实现。

2026-11-01 文件精简将两个相关源码目录从 92 个 Python 文件减少到 85 个，保留 26 个旧路径兼容文件。合并关系：

- `learning/depth_config.py`、`learning/gmt_config.py` → `learning/config.py`。
- `task_config/recovery.py`、`task_config/randomization.py` → `task_config/mdp.py`。
- `gmt_contract.py`、`asset_compat.py` → `protocol.py`。
- `convergence.py` → `metrics.py`。

被合并模块的旧 import 路径由各包 `__init__.py` 中的显式别名保留；agent 和 recovery 配置类保留原有 pickle 身份。没有自定义导入查找器。别名初始化只加载标准库代码，共享 MDP 导入不会提前加载学习算法或仿真运行时。独立实验监督脚本直接读取 `metrics.py`，仍不启动 Torch/CUDA。

平地与深度导出继续保留各自的网络包装和输入协议，在 `exporter.py` 共享物理状态恢复、ONNX 验证、manifest 字段、暂存发布及旧导出清理。所有图验证通过后才替换已有导出文件。完整图、encoder、decoder 和深度 encoder 的名称与接口不变。

`TerrainMap.from_scene` 保留为旧接口，调用时才转交给场景适配层；新的环境适配代码直接调用 `scene_terrain.rasterize_scene`。FK 读取模型文件时需要 USD 或 MuJoCo 的模型读取库，但不会再为获取名称而导入 IsaacLab 机器人或任务配置。

## 参数入口

每个环境配置持有独立的 `mdp: SuperMimicMdpCfg`。真实仿真奖励与想象轨迹使用同一个 `TrackingMath.mdp_cfg` 快照；环境记录的 `root_height` / `root_tilt` 原因也调用同一终止函数。

- `env.mdp.rewards`：八个基础奖励。六个高斯项分别有 `weight` 和 `std`；`action_rate_l2` 与 `joint_limit` 是带负号的权重。
- `env.mdp.sonic`：四个 SONIC 奖励的权重、局部点误差尺度、角速度死区及电机利用率惩罚参数。是否启用仍由原来的 `env.sonic_rewards` 控制。
- `env.mdp.termination`：相对参考的高度阈值、重力投影差阈值，以及想象生存概率的平滑宽度。`root_tilt` 的单位不是角度。
- `env.mdp.recovery`：起身分支的高度/重力奖励权重，以及绝对跌倒判据的平滑宽度。
- `env.mdp.world_error.training_floor`：世界模型误差归一化下限，依次对应根部位置、旋转、线速度、角速度、关节位置、关节速度。
- `env.mdp.world_error.prediction_scales`：世界模型诊断指标的物理尺度，顺序同上；不改变世界模型训练损失。

原有起身任务的 `env.recovery_height_std`、`env.recovery_height_fraction`、`env.recovery_upright_min`、`env.recovery_align_*`、`env.recovery_grace_s` 等继续保留。这些值已经属于任务配置，默认值集中在 `task_config/mdp.py`，以免改变现有命令和 checkpoint 的 recovery 字段。

`agent.world_error_scales` 保留为诊断尺度的旧别名。只修改任意一个入口时按该值生效；两个入口都显式偏离默认值且不一致时立即报错。新命令建议使用 `env.mdp.world_error.prediction_scales`。

训练命令仍是：

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file data/ --logger tensorboard --viz none
```

例如，**新实验**可以通过现有配置覆盖机制修改奖励，而不编辑算法源码：

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file data/ --logger tensorboard --viz none \
  env.mdp.rewards.motion_global_root_pos.weight=0.5 \
  env.mdp.rewards.motion_global_root_pos.std=0.3 \
  env.mdp.termination.root_height=0.25
```

上例仍使用原默认值。所有奖励仍只乘一次控制周期 `dt`；基础理论最高每步奖励仍为 `5 × dt`，当前 Flat-GMT 任务启用附加奖励后为 `7 × dt`（`dt=0.02` 时为 `0.14`）。修改权重时，episode 归一化回报使用的最高每步奖励随实际配置更新。GMT 新采样器不再用奖励回报决定采样概率。

当前 `Tracking-Flat-A3U-SuperMimic-gmt-v0` 的 VR 项对齐 GMT-Sonic：`torso_Link` 局部坐标系，双腕与双脚踝原点共四个点，零偏移，权重 2.0，尺度 0.1 m。真实仿真与想象轨迹共用同一计算。抗抖仍使用 torso 与双腕；两个电机 TN 项保持原定义。

任务在 `tasks/supermimic/gmt_env_cfg.py` 中选择 `env.mdp.sonic.vr_revision=2` 和权重 2.0。schema 中的 revision 1、权重 3.0 保留为历史 checkpoint 缺少字段时的解释方式，不是当前 Flat-GMT 任务的训练默认值。旧 revision 1 的 pelvis 三点定义仅用于历史配置恢复；未启用附加奖励的其他任务维持原有默认配置。

新 checkpoint 的 `reward_configuration` 记录 revision 2、四点与 torso 锚点。旧权重仍可按保存的奖励定义 play/evaluate/export；严格续训检查会拒绝新旧奖励目标混用。

## GMT 分层采样与动作统计

`Tracking-Flat-A3U-SuperMimic-gmt-v0`、`Tracking-Terrain-A3U-SuperMimic-gmt-v0` 和 `Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0` 默认使用 `learning/sampling.py` 中的 `HierarchicalSampler`。两个原始 SuperMimic 任务仍使用 `ReturnSampler`。训练入口和任务名不变。

参数集中在 `task_config/sampling.py`，通过 `env.commands.motion.sampling.*` 覆盖。例如 `env.commands.motion.sampling.difficulty_max_mult=4.0`。它们不属于奖励或算法超参数；没有增加能力类别的固定配额。

采样流程沿用 GMT-Sonic 的主要设计：

1. 先选动作。先验来自动作时长；使用已有 motion YAML 时保留其先验权重。难度为身体位置跟踪误差加锚点高度误差，再加 `0.1 × (1 - 存活率)`。位置误差上限为 1 m。存活率按本次实际步数除以 `min(剩余参考转移数, episode 上限)`，正常走完片尾不会被当作失败。
2. 成功 episode 的误差更新 clip/bin 的 EMA，系数为 0.05；失败 episode 通过存活率和结束 bin 的失败统计参与，避免把倒地误差重复算进难度。clip 收集至少 2000 个有效跟踪步后参与难度调整；bin 跟踪可靠度在 400 步达到 1，失败统计可靠度在 20 次访问达到 1。
3. clip 难度相对可靠动作中位数取平方，原始难度倍数限制在 `[0.25, 4]`，归一化后保留 2% 时长先验。这个范围约束的是归一化前的倍数，不是最终动作概率相对先验的严格倍数界限。
4. 再在动作内选时间段。采用相同的有限难度倍数与前移平滑核 `[1, 0.4, 0.16]`。访问至少 20 次且失败率达到 98% 的时间段乘以 0.2；普通 bin 的条件概率下限为均匀概率的 0.33 倍，长期失败 bin 为 0.02 倍，上限为 3 倍。该降权作用于动作内部；只有一个有效 bin 时，归一化不能进一步降低整条动作的概率。
5. 保留 `env.commands.motion.reset_min_remaining_s=1.0`，仅在满足剩余时长的有效范围内随机选起始帧；不足一秒的动作从第 0 帧开始。无效片尾概率为零，不通过裁剪随机结果来堆积概率。使用固定 2 秒 bin，末段可以较短；GMT-Sonic 则按动作总长度近似等分。没有复制 Sonic 的参考时间频率抖动。

采样 warmup 为 150 秒仿真控制时间，随后用 1000 秒线性过渡；不随并行环境数放大。warmup 内的跟踪误差不进入 EMA，包括横跨边界的 episode。专门的起身任务仍使用其原有随机倒地初始状态，其统计因此也包含起身难度。

所有身份、误差和失败标志在自动 reset 前捕获；失败记到最后执行转移的源帧所属 bin。episode 统计缓存按 episode 时长分配，不按最长动作给每个环境分配整库缓存。显式关闭 timeout 时才按完整动作的实际最大长度分配。

采样状态使用独立版本 `gmt_hierarchical_v1`。新 checkpoint 保存物理统计、采样进度、先验和配置，续训检查配置一致。旧 checkpoint 的一秒 bin 回报无法恢复这些物理统计，因此恢复旧 checkpoint 时会明确打印迁移信息、重建采样统计并重新开始采样 warmup；网络和优化器仍按原机制恢复，actor 的训练 warmup 不会因此重启。原有奖励/网络协议兼容检查仍然有效。

`sampling_return_*` 保留为诊断值，不影响新采样概率。新增采样日志包含动作最大概率、可靠动作占比、物理误差、平均存活率和长期失败 bin 占比。已有 `motion_stats.csv` 继续使用实际采样分布刷新。

`Policy/mean_action_std` 记录策略实际输出的变化：在每轮采集窗口内，对加探索噪声、裁剪及关节目标缩放之前的 actor 输出，分别沿所有环境和控制步计算每个动作维度的总体标准差（`correction=0`），再对动作维度取平均。每轮独立统计，不混合不同关节的均值，也不将各时间步的标准差直接平均。统计使用流式矩合并，不保存整轮动作张量；单位是策略动作空间的数值。CSV 列名为 `mean_action_std`，终端显示 `Mean action std`。

此前新增的 `Policy/mean_noise_std` 记录的是固定 `agent.action_noise`，没有满足“策略实际输出动作标准差”的需求，现已替换。GMT-Sonic 原有的同名噪声指标保持其原本含义；历史日志不会被改写。探索噪声及实际执行动作的计算方式没有变化。

## 统计口径与收敛判断（metrics protocol v3）

每次启动训练会在日志目录保存 `metrics_protocol.json`，包含版本、实际 TensorBoard tag 映射、各类指标的样本来源、统计窗口、单位和归一化定义。在线日志与离线 `scripts/supermimic/export_tensorboard.py` 共用映射；离线工具优先读取该次训练保存的映射。checkpoint 格式仍为 v2，此处 v3 仅指统计协议。

本次纠正以下统计错误，不修改奖励、采样概率、探索噪声、梯度或优化目标：

- `Policy/mean_action_std` 统计真实采集的原始 actor 输出标准差；`Policy/action_abs_mean` 统计同一批输出的绝对值均值。此前 `action_abs_mean` 来自世界模型想象轨迹，现单独记录为 `Imagination/action_abs_mean`。标准差跨环境和时间统计，受参考动作多样性影响，不是时间差分抖动指标。
- GMT 使用 torso 锚点；原 `Tracking/root_position_error_m` 名称不准确，改为 `Tracking/anchor_position_error_m`。计算中的锚点不变。
- `Tracking/joint_position_rmse_rad` 先合并所有有效环境、时间步及主动关节的平方误差，再开方。此前先对每步开方再平均，不能称为整个采集窗口的 RMSE。`Metrics/motion/error_joint_pos_rms` 则继续表示逐帧关节 RMS 的均值，两者有意保留不同定义。
- 无效物理状态携带的零占位误差不再参与跟踪均值。`Tracking/valid_samples` 和 `valid_fraction` 报告有效样本覆盖率；完全没有有效样本时误差缺失，不制造完美的零误差。失败、轨迹长度和回报仍包含这些失败事件。
- `Critic/value_mean` 与 `target_mean` 使用更新后的同一个输入 normalizer 和相同有效掩码，避免使用两个归一化快照比较。
- 世界模型首、末步误差按有效窗口数合并各优化 batch；depth 首步也应用有效掩码。无有效窗口时省略误差。新增 `train_scaled_mse_valid_steps`、`train_valid_step_fraction`、首末有效窗口数；原 `Loss/world` 仍是优化时的时间求和目标。
- 感知地图 RMSE 按有效监督权重合并，零监督时不再报零误差；`Perception/supervised_weight` 显式报告监督量。训练目标 `height_mse` 保留原优化 batch 平均。
- 采样器内部存活 EMA 更名为 `sampling_survival_ema_visited_mean`，只汇总已完成过 episode 的动作；它有 EMA 初始化偏差，不是当前 episode 成功率。尚无可靠跟踪样本时采样误差均值/最大值缺失。

### 真实仿真：逐步统计和完整 episode 统计

`Train/mean_step_reward` 是本轮采集的全部环境 × 控制步平均，包括终止步。`Train/mean_reward`、`Episode_Reward/*`、`mean_episode_length`、`episode_failure_rate` 和 `Episode_Termination/*` 使用最近 `agent.episode_buffer_size` 个已完成 episode（默认 100，不足时使用已有数量；下文 100 均指这个默认窗口），每个 episode 权重相同。奖励项是逐步加权奖励的轨迹累积和，各项相加等于 `mean_reward`，不除以 episode 长度。`Train/episodes_ended` 则只计本轮结束数量；它不是上述滚动均值的样本权重。

`episode_normalized_return` 为每个 episode 的未折扣回报除以“进入时计划步数 × 最大单步奖励”，再对最近完成的 episode 求平均。计划步数取剩余参考长度与剩余时间上限的较小值，早摔不缩短分母，负惩罚可使结果为负。它比原始回报更适合不同片段长度的比较，但仍受自适应起点和动作分布影响。`mean_episode_length` 被正常 `clip_end` 限制，不能单独等同于站稳/存活能力。

`episode_failure_rate` 的分母是最近完成的 episode；`Collect/terminated_transition_fraction` 的分母是本轮所有 transition，两者不能混用。终止原因非互斥：`fallen` 包含 `root_height`、`root_tilt`、无效物理等；同一步还可能同时达到超时或片尾，所以各项不要求相加等于 1。

`Metrics/motion/error_*` 是本轮全部有效 transition 的均值；`ep_error_*` 先计算每个 episode 有效帧均值，再在最近 100 个完成 episode 中等权平均。完全无效的 episode 仍推进该窗口，只是不提供误差样本；避免长期失败后仍显示过期的低误差。位置单位 m，姿态角 rad，速度 m/s 或 rad/s，`mpjpe` 为 mm。`error_joint_pos` 是主动关节误差的 L2 范数，不是单关节平均误差。

### 世界模型与想象轨迹

`WorldModel/train_scaled_mse_1step` / `...Nstep` 先除以训练中的动态输出标准差与配置误差下限的逐维较大值，再平方归一化，数据来自 replay。`WorldModel/online_prediction_nse_*` 使用固定物理尺度，采集后、世界模型更新前计算；这里 NSE 指 normalized squared error，不是 Nash–Sutcliffe efficiency。固定尺度更适合看预测误差变化，但在线状态分布依然变化，不能冒充固定验证集性能。

`Loss/world_per_step = Loss/world / world_window` 的分母含无效时隙；新增 `train_scaled_mse_valid_steps` 只除以有效预测步数，结合有效比例判断误差下降是否只是无效样本增加。`Loss/critic` 是各 critic minibatch 平方误差总和除以“优化 epoch 数 × rollout batch 大小”；`Loss/critic_per_step` 除以各 epoch 有效 transition 总数，仅全 H 步均有效时等于 `Loss/critic / H`；`Loss/*grad_norm` 为裁剪前范数。

`Imagination/mean_step_reward` 和 `Imagination_Reward/*` 是 H × batch 的单步平均，参考无效位置置零，未乘 survival。`Imagination/survival` 是完整 H 步软 continuation 乘积的均值，不能当真实成功率。`Imagination/survival_weighted_undiscounted_return` 是乘此前 survival 的无折扣奖励和，不含终端 critic bootstrap。`Imagination/objective` 则包含折扣和终端价值，与 `Loss/actor` 符号相反。这些指标改善，不能单独证明真实控制改善。

### 与 GMT-Sonic、历史日志的比较限制

GMT-Sonic 的 IsaacLab `Episode_Reward/*` 将 episode 奖励项之和除以配置的 `max_episode_length_s`；SuperMimic 保留用户要求的整条轨迹奖励。Sonic 的同名瞬时跟踪项主要来自 reset 时刻，并按 reset 批次汇总；SuperMimic 使用当前采集窗口全部 transition。相同 tag 不代表相同统计窗口，不能直接叠图解释量级差异。

`sampling_return_*` 是采样器带 bootstrap 的折扣回报 EMA，既不是 `episode_normalized_return`，也不是新 GMT 分层采样的难度依据。`sampling_entropy` 是全局“动作 × bin”联合分布归一化熵，Sonic 的 bin 熵为条件分布聚合；`sampling_top1_bin` 是展平 bin 索引除以总 bin 数；`sampling_visited_fraction` 统计作为已完成 episode 起点的有效 bin，不能视为遍历过全部帧的比例。

`motion_stats.csv` 使用每个报告窗口的统计并以 EMA 0.2 平滑，不是最近 100 个 episode。为兼容既有消费者，旧列 `root_xy_m` 保留名字，实际为配置锚点（GMT 是 torso）的 XY 误差；`joint_rmse_rad` 为逐帧关节 RMS 平均的 EMA。新增 `valid_tracking_steps` 与原始 `observed_steps` 区分跟踪有效帧和真实采集步数，旧 checkpoint 恢复时无法追溯历史无效帧，旧计数按原有效计数解释。

旧训练 event 不改写，也无法从旧标量还原原始动作标准差。离线导出旧 CSV 保留旧噪声指标含义，将历史想象动作均值归入 `Imagination`；新训练使用协议 v3。比较修复前后的关节 RMSE、有效误差和动作指标时应分段，不能将统计修正造成的跳变判断为策略变化。

### 应当如何判断收敛

训练期间联合看真实 `episode_normalized_return`、`episode_failure_rate`、`ep_error_*` 和逐动作报告，同时查看采样分布与有效样本覆盖率。原始 reward、episode 长度、actor loss、想象 survival 和动作标准差都不能单独作为收敛依据。

比较 checkpoint 是否退化，需要固定同一组完整参考、起点、仿真参数、随机种子和关闭探索噪声的评估，按动作等权汇总成功率、归一化回报及物理跟踪误差。行走能力应单独保留固定的站立/行走验证子集；这只改变评估，不改变训练能力配额。训练均值下降既可能是采样变难，也可能是真实退化，只有固定评估能区分。这次不自动开始长程训练或全库评估。

2026-11-02 回归：统计、历史日志工具、checkpoint 恢复和采样相关测试 74 passed（沙箱跳过 1 个 CUDA 测试）；学习/深度编译测试 26 passed；真实 RTX 4090 上 CUDA/Inductor/BF16 与采样测试 16 passed。平地 20 轮、地形 12 轮小规模训练完成，分别逐项核对 127/130 个 CSV 与 TensorBoard 指标一致，奖励分项相加等于完整 episode 回报。梯度一致性测试确认诊断修正不改变原优化目标。完整验证记录在 `tmp/supermimic_metric_audit/validation.json`。

该次地形冒烟的 PT、完整/分离 ONNX 正常保存；RKNN 完整模型动作校验通过，但分离 encoder 校验最大差异为 0.25，未通过原有容差，导出器拒绝发布整个 RKNN bundle。本次未修改转换器或放宽校验，该问题不计入通过项。平地完整/分离 ONNX、RKNN 导出通过。

## 恢复与部署兼容

- 网络层、输入顺序、FSQ、参数键名和 persistent buffers 保持不变；算法版本和 checkpoint 格式版本不递增。
- 新 checkpoint 的 `contract.mdp_configuration` 保存完整任务数学配置，同样写入运行目录的 `supermimic_contract.json` 和导出 manifest。
- 旧 checkpoint 没有这个字段时，按历史固定默认值解释；现有 SONIC 启用状态、起身参数、机器人资产校验仍分别沿用原字段。
- 完整续训会检查奖励、终止阈值和世界模型训练误差下限，避免在不知情时更换训练目标。诊断用的 `prediction_scales` 和原有日志/编译运行选项仍可改变。
- Play/evaluate 在创建环境前恢复保存的数学配置。命令行显式指定的 `env.mdp.*` 覆盖只影响对应字段。
- ONNX 的完整/拆分接口以及后续 RKNN 转换接口保持不变；导出仍只保留最新一套文件。
- 原有完整恢复不保存仿真/replay 内存状态，恢复后重新采集 replay；本次没有改变这一行为。

## 回归检查

```bash
PYTHONPATH=source/whole_body_tracking:tests OMP_NUM_THREADS=2 \
  python -m pytest -q tests/test_supermimic*.py \
  tests/test_rknn_export.py tests/test_checkpoint_rknn_hooks.py
```

`test_supermimic_refactor.py` 覆盖旧/新模块身份、旧 pickle 路径、分层依赖、五任务配置序列化与隔离、配置到奖励/终止/世界误差的传播、旧 checkpoint 默认值与不匹配拒绝、play 配置恢复和可微编译。现有测试继续覆盖优化器恢复、采样、被动足、起身、深度任务和完整/拆分 ONNX。

### 2026-11-01 文件精简验证

- 常规回归 333 项通过、104 个子检查通过；单独运行四变体编译/学习/恢复/导出测试，1 项与 4 个子检查通过。
- 13 项因无 CUDA 或未配置指定版本的可选 vibed 参考仓库跳过；本次验证范围为 CPU，不包含 GPU 物理仿真训练。
- 五个任务的环境与 agent 配置和精简前一致，统一训练入口 `--check` 全部通过。
- 五种数学配置的 154 个奖励、诊断、梯度、终止和世界模型输出张量逐元素完全一致；固定种子的采样结果、概率与保存状态也完全一致。
- 实际 60000、22000 轮 checkpoint 的网络和优化器恢复成功，策略输出与旧代码完全一致。
- 实际平地权重以及深度、被动足、起身测试权重的完整/拆分 ONNX 文件字节与 manifest 内容均与精简前一致。RKNN 导出工具及 checkpoint 导出调用的回归测试通过，未在此验证中重新生成 RKNN 二进制。

本地完整记录：`tmp/supermimic_simplify_validation/summary.json`；日志和导出对照保存在同一目录。

### 2026-11-02 分层采样验证

- CPU 全量回归：356 项与 119 个子检查通过，13 项因沙箱无 CUDA 或可选参考库未配置跳过；五个任务统一入口 `--check` 全部通过。
- 宿主机 RTX 4090 补测：新采样器 5000 动作库的 CUDA 概率、起始帧、统计更新及恢复测试通过；Inductor/bf16 世界模型、actor、critic 在线更新回归通过。
- 通过 `scripts/train.py` 完成平地 32 环境 / 40 轮、地形 8 环境 / 20 轮、起身 16 环境 / 60 轮的小网络物理冒烟测试。物理冒烟使用 bf16、关闭算法编译，编译路径由上述独立 CUDA 学习测试覆盖。
- 从平地第 40 轮 checkpoint 续训到第 42 轮成功，采样控制步从 116 延续到 137，累计 reset 统计未清零；CSV、TensorBoard、动作排名和完整/拆分 ONNX、RKNN 导出均通过。
- 5000 动作库 CUDA 微基准中，新采样每次约 1.18 ms、旧采样约 0.36 ms；这是抽样调用耗时，不是整轮训练耗时。短程测试验证运行通路，不代表最终策略稳定性。

本地结果、运行目录和验证范围：`tmp/supermimic_hierarchical_validation/summary.json`。首次独立 CUDA 学习测试在 180 秒诊断堆栈输出时异常退出；去除该诊断定时器后同一测试通过，详情保留在该目录。
