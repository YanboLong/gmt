# A3U Sonic v1：动作池与 DLC 多节点训练

任务 ID：`Tracking-Flat-A3U-Sonic-v1`。统一训练入口仍为 `scripts/train.py`。
任务注册文件 `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/a3u/__init__.py`
中有 v0/v1 对比注释。

当前原生抽池启动脚本只读取 `config/a3u/data.yaml`，在这一份 YAML 中引用公共索引、选择训练目录、
设置版本/子目录/类别权重，通过 `GMT_DATA_CONFIG` 选择实验配置。
修改训练范围和权重无需生成新的索引。完整配置及迁移规则见
[训练数据配置](../config/a3u/README.md)。以下早期 coverage 换池说明不代表当前 `s0_native` 的调度策略。

## 数据与训练行为

- v0：每个 rank 全量加载选中动作，训练中不换池。
- v1：先建立 CPU 元数据目录，只加载本 rank 的动作池；默认最多 1,024 条、4,000,000 帧，
  每 500 次完成的训练迭代替换约 25%。各 rank 在两次 rollout 之间同步，只重置引用已换出动作的环境。
  保留其余环境的当前帧、观测历史、回合统计和策略记忆，并重映射动作的局部 ID。
- 保持 v0 的机器人、物理、观测、奖励、Sonic 网络和 PPO 超参数。
  参考数据仍是 GMT 的六组预计算数组，不引入 S0 的 PKL/FK、SMPL 或 v2_hybrid 困难动作重放。
- 数据池规划移植自 `LHM-Robot/S0/gear_sonic/utils/motion_lib/motion_pool_rotation.py`：
  按数据集分层配额、共享种子固定打乱。渐进模式使用稳定 rank 分片内的重叠窗口；
  数据集较小时允许跨 rank 重叠，同一 rank 内不重复。
- 帧数预算使用各数据集配额内最长的 q 条动作之和计算固定保守配额，避免简单截断导致尾部动作永远不被加载。
  因此实际驻留量可能低于预算；如果连每个数据集的一条最长动作都放不下，会明确报错。
  A3U 29 关节、14 跟踪刚体的六组 float32 数据约 960 字节/帧，百万帧约 916 MiB，
  此预算不包含仿真、网络、rollout 和采样统计。旧池在新池上传前释放。
- JSON 索引仅记录相对路径、帧数、FPS、文件大小、数据集及权重。制作索引读取 NPZ 头部，
  无需解压整条参考数组；使用现成索引启动时不扫描数据目录、不逐条 stat 全库。
  NPZ/目录/原有 GMT YAML 也可直接传入，此时只有 rank 0 扫描并广播索引。
- 使用命名轴对齐，保留 GMT 四元数转换。v1 严格要求 FPS 等于控制频率（当前 50 Hz），
  不自动重采样；不匹配的数据应离线转换。
- 无 YAML 权重时，数据集基础份额由全库帧数决定；显式权重时使用 YAML 的数据集份额。
  池内仍按帧数和 GMT 难度采样。池选择会改变短期采样分布；覆盖表示“加载过”，不等于充分训练。
- clip/bin 自适应统计按全局动作 ID 缓存在 CPU，返回池中时恢复；`global_sim_step` 连续。
  checkpoint 记录下一次迭代及池配置，每个 rank 另存采样状态到 `motion_pool_state/model_N.pt/rank_XXXXX.pt`。
  恢复时将 sidecar 与模型一起保留，并校验索引、拓扑、种子、预算和采样 bin 配置。
  不保证仿真/RNG 的逐位恢复。
- 换池/异常重置后的 critic 输入使用当前归一化参数，且不重复计数。v1 在 rollout 和 PPO 更新内
  固定变换，成功更新后跨 rank 合并新增样本矩；旧公共统计只计算一次，失败 rollout 的统计一起回滚。
  至少训练 4000 轮且完成一次池调度覆盖后才冻结，取消第一池内的 1e8 样本上限。actor 仍是 Identity。
- 人工 reset 不进入正常回合日志；v1 的回合奖励、长度和 reset 均值按完成回合数跨 rank 加权，
  不再只取 rank 0 最后 100 个回合。新增 `Train/mean_step_reward`、`Train/completed_episodes`、
  `MotionPool/reset_envs` 和归一化状态。`Episode_Termination` 是各 rank 最近终止状态占比的均值。

## 580 现有路径

2026-11-12 只读核对：

- 数据：`/mnt/workspace/yanbo/src/gmt/data/{v1-1105,v2-1105,v3-1724}`。
- 运行仓库：`/opt/yanbo/gmt`，其 `data`、`logs` 链接到 CPFS。
- Python：`/mnt/workspace/yanbo/envs/gmt_newton/bin/python`。

现在统一在 `config/a3u/data.yaml` 的 `datasets` 中选择训练目录。
新增/删除动作或修改数据后应重新生成索引；训练期间将索引和数据视为不可变快照。
加载驻留动作时检查文件大小、实际帧数/FPS和数组合法性，索引摘要不等价于全库内容校验和。

以下命令需要先在用于 DLC 的代码副本中部署本次更改；不会由启动脚本自动覆盖 580 上正在训练的代码。
先在挂载同一 CPFS 的实例上制作一次索引，不要让每个 DLC worker 重复制作：

```bash
cd /opt/yanbo/gmt
/mnt/workspace/yanbo/envs/gmt_newton/bin/python tools/build_motion_index.py \
  /mnt/workspace/yanbo/src/gmt/data \
  --output /mnt/workspace/yanbo/src/gmt/data/a3u_all.json
```

索引路径相对于索引文件保存，整体移动数据和索引可保留相对布局。
单独改变数据挂载位置时，训练参数可加 `env.commands.motion.motion_data_root=/新挂载/data`。

## DLC 启动

根据团队[阿里云使用指南](https://yuanceai.feishu.cn/wiki/YAojwSigJiCo6PkDb2xc1IUXnVH)，
DLC 不会自动加载用户 `.bashrc`，启动目录也不能假设是仓库目录；使用显式 Python 和脚本路径。
镜像应包含可运行 GMT 的 Isaac Lab/仿真依赖，所有节点应挂载同一 CPFS 数据、环境和日志目录。
580 的本地 `/opt/yanbo/gmt` 不会仅因挂载 CPFS 就自动出现在 DLC：需将部署代码包含在镜像内，
或将独立代码副本挂载到每个节点，并相应替换下面的脚本路径。

[阿里云官方启动示例](https://help.aliyun.com/zh/pai/product-overview/distributed-training-dlc-quickstart)
中，DLC 注入的 `WORLD_SIZE` 和 `RANK` 在节点入口表示**节点数和节点编号**。
`train_dlc.py` 将其传给 torchrun；torchrun 子进程的同名变量才表示 GPU 进程数与全局 rank。
例如 DLC 配置 4 节点、每节点 8 卡，在每个节点运行相同命令：

```bash
/mnt/workspace/yanbo/envs/gmt_newton/bin/python /opt/yanbo/gmt/scripts/train_dlc.py \
  --nproc-per-node 8 \
  --log-root /mnt/workspace/yanbo/src/gmt/logs/rsl_rl \
  -- \
  --motion_file /mnt/workspace/yanbo/src/gmt/data/a3u_all.json \
  --num_envs 12288 --max_iterations 100000 --run_name a3u_sonic_v1_poolfix_12288 \
  --viz none \
  env.commands.motion.max_motions_per_rank=1024 \
  env.commands.motion.max_frames_per_rank=4000000 \
  env.commands.motion.pool_replacement_fraction=0.25 \
  env.commands.motion.pool_interval_iterations=500 \
  env.commands.motion.load_stagger_seconds=2
```

任务默认就是 Sonic v1；也可显式传 `--task Tracking-Flat-A3U-Sonic-v1`。
`--num_envs` 是每个 GPU 进程的环境数；4×8 卡、每卡 12288 环境合计 393216 环境。
节点数由 DLC 提供，脚本不会替用户创建/提交 DLC 任务。
在 `--` 之前加入 `--dry-run` 只打印命令，不创建进程或导入仿真。
本地演练可显式传 `--nnodes 2 --node-rank 0 --master-addr <主节点地址> --master-port 29500`。

`--log-root` 设置 `GMT_TRAINING_LOG_ROOT`，v1 实验目录为 `a3u_flat_sonic_v1`。
rank 0 创建并广播 run 目录名、统一解析 resume checkpoint，仅 rank 0 写模型与主日志。
每个 rank 写 `motion_pools/rank_XXXXX.jsonl`，包含全库索引、池摘要、实际帧数/字节和加载耗时；
`motion_pools/catalogue_<摘要>.json` 保存对应全库快照，便于将全局索引还原为动作路径；
单卡回放可更换动作集，不要求匹配训练池的拓扑，也不会覆盖原数据快照。
这里加载耗时包含等待慢 rank 的时间，换池会产生停顿，并非后台无阻塞流式读取。

所有 rank 在进入 PPO 前共同传播元数据或动作加载异常；进程组默认超时 1800 秒，
可通过 `GMT_DIST_TIMEOUT_SECONDS` 修改。`--max_restarts=0` 避免 torchrun 静默重启重训。
使用 `--resume --load_run <目录名> --checkpoint model_XXXX.pt` 恢复（放在 `--` 后）。
旧 checkpoint 与新池契约不一致时，必须显式加 `env.commands.motion.pool_resume_replan=true`：
保留模型和优化器，丢弃旧分片采样状态，并从恢复位置重新等待一次覆盖后再冻结归一化。
重规划只允许同一 catalogue；换数据索引仍会拒绝。旧冻结的 critic 统计恢复更新后可能有适应期。

NCCL/eRDMA 网卡与插件设置取决于实际 DLC 资源和镜像，启动器继承平台提供的设置，
不硬编码 HCA、网卡名，不自动禁用 IB。如需卡隔离，可沿用 `GMT_DIST_PHYSICAL_GPUS=0,1,...`，
列表长度必须等于本节点进程数，各节点按本机 GPU 编号设置。

## 验证范围

CPU 测试覆盖真实 NPZ 的索引/加载/换池、帧数预算、跨 rank 覆盖、恢复配置、
两进程 Gloo 同步及单 rank 数据损坏时的错误传播，另有训练循环换池边界与 DLC 参数转换测试。
未在 DLC 上启动训练；GPU NCCL/eRDMA、镜像启动和真实仿真吞吐仍需部署后的多节点 smoke run 验证。

## 2026-11-13 修复后的默认启动

本次代码位于 580 的 `/mnt/workspace/yanbo/src/gmt/test_32_gpu/gmt_sonic_20261113_v1`，
DLC 对应 `/cpfs01/user/S0/yanbo/src/gmt/test_32_gpu/gmt_sonic_20261113_v1`。
该副本与 580 的 `/opt/yanbo/gmt` 独立。
启动脚本默认运行自身所在仓库，也支持 `GMT_CODE` 显式指定，避免悄悄运行镜像内旧代码。
现有索引可复用，无需重新扫描。保持当前挂载、每卡 12288 环境、TensorBoard、100000 轮。

```bash
env -u GMT_CODE -u GMT_RESUME_RUN -u GMT_CHECKPOINT \
  GMT_POOL_RESUME_REPLAN=false \
  bash /cpfs01/user/S0/yanbo/src/gmt/test_32_gpu/gmt_sonic_20261113_v1/dlc_scripts/launch_a3u_sonic_v1.sh \
  --run_name a3u_sonic_v1_fresh_12288 --resume false
```

上述命令清除继承的代码路径及恢复参数，并显式设置 `--resume false`，从头初始化模型和优化器。
启动脚本从自身所在仓库运行，`--run_name` 可按实验修改，无需为每次实验维护单独的包装脚本。
从旧 run 恢复则使用普通入口：

```bash
GMT_RESUME_RUN=2026-11-12_19-33-47_a3u_sonic_v1_dlc_12288 \
GMT_CHECKPOINT=model_2500.pt \
GMT_POOL_RESUME_REPLAN=true \
bash /cpfs01/user/S0/yanbo/src/gmt/test_32_gpu/gmt_sonic_20261113_v1/dlc_scripts/launch_a3u_sonic_v1.sh
```

真实 253655 条索引在 32 卡下的每卡 v1/v2/v3 配额为 **22/49/953**，每次前进 **6/13/239** 条，
共 258 条（25.2%）。28 个窗口覆盖全库；从零开始在第 13500 轮进入最后一个窗口，第 14000 轮
才满足归一化冻结条件。“覆盖”仅表示加载过，不等于充分训练。当前仍重建整个常驻 tensor bank，
25% 是动作集合替换比例，不表示只做 25% I/O。

## S0 换池处理对照

参考 `LHM-Robot/S0/gear_sonic` 的以下实现：

- `utils/motion_lib/motion_pool_rotation.py` 按条数分配各数据集池大小，固定随机顺序推进覆盖游标；
  GMT 增加帧预算和稳定 rank 分片内的重叠窗口。
- `trl/trainer/ppo_trainer.py::_maybe_rotate_motion_pool` 在 rollout 边界同步、可选同步采样统计、
  rank 错峰加载、传播错误并 reset 全部环境。GMT 保留同步保障，改为只 reset 被换出动作的环境。
- `envs/manager_env/mdp/commands.py::rotate_motion_pool` 重建动作索引、未来帧与时间状态；
  GMT 映射保留动作的局部索引，保留其当前帧，并保护部分 reset 时的观测历史。
- `utils/motion_lib/v2_hybrid_pool.py` 混合覆盖池与困难动作重放，复用全库采样状态。
  GMT 采用按全局 ID 保留统计的思路，尚未实现困难动作回放池或全库跨 rank 难度同步。
  大数据集的稳定分片使动作由同一 rank 管理；小数据集复制时各 rank 独立保存统计。
- S0 的 `sync_running_mean_std` 在训练迭代后同步归一化；GMT 在同一边界合并新增样本矩。

## 固定动作集评估

生成一次数据集均衡的 96 条监控集（每组 32 条，不读取 NPZ 数组）：

```bash
python tools/build_fixed_motion_eval.py /mnt/workspace/yanbo/src/gmt/data/a3u_all.json \
  --output /mnt/workspace/yanbo/src/gmt/data/a3u_eval_fixed_v1.json
```

在单独空闲 GPU 上，使用没有 torchrun 分布式环境变量的终端运行：

```bash
bash dlc_scripts/evaluate_a3u_sonic_v1.sh <run目录名> model_2500.pt
```

同一 seed、384 环境、固定 env→clip 分配，从动作起点运行 500 步，无自适应采样和换池。
结果在 run 下的 `evaluations/model_2500.json`，包括索引摘要、每步奖励、每环境第一个回合的
奖励/长度（含未结束回合）、完成回合数和跟踪指标。这是固定训练监控集，**不是未见动作泛化测试集**。
同时看训练每步奖励、完成回合数、强制 reset 数和固定评估，不应只凭换池瞬间的回合均值判断策略崩溃。

## 580 上的 TensorBoard

在 580 的 tmux 中运行，保留整个日志根目录，run 名称与普通 `tensorboard --logdir` 相同：

```bash
bash /mnt/workspace/yanbo/src/gmt/dlc_scripts/tensorboard_580.sh
```

默认监听 `127.0.0.1:6007`，本地已有 `16010 → 580:6007` 的 SSH 转发可继续使用。
`GMT_TB_PORT`、`GMT_TB_LOGDIR`、`GMT_TB_PYTHON` 可覆盖默认值。
默认使用 `--load_fast=true` 和独立的 Rust 重试读取器，开启完整 CRC 校验。
可执行文件默认在 `dlc_scripts/_tensorboard_fast/rustboard`；
`GMT_TB_DATA_SERVER_BINARY` 可指定其他已验证的修复版二进制。
若该文件不存在，脚本会停止并提示构建，不会静默使用未修复的原版读取器。
Rust 读取线程池默认 4 个线程，可通过正整数 `GMT_TB_RELOAD_THREADS` 调整；
这个限制只作用于 TensorBoard 监控进程，不修改训练进程的线程配置。

原 Rust 读取器遇到记录头 CRC 错误会放弃该文件，不再重试。
修复版保留最后一条有效记录的边界，读取失败后从该位置重新打开并校验；
不跳过损坏记录，不重复计入已读记录，也不阻塞其他任务的刷新。
同一 run 内若较早文件存在未解决的 CRC、不完整记录或缺失，会先等待恢复，再读取较新文件，
以保留续训事件的先后顺序；其他 run 不受影响。整个 run 目录删除会正常移除。
如有意删除活跃 run 中的一份旧事件文件，可能需要重启 TensorBoard 以接受新的文件集合。
构建入口、版本和校验信息见 [Rust 读取器说明](../tools/tensorboard_fast/README.md)。
构建产物独立于共享 Python 环境，不需要重打 DLC 镜像或重启训练。

从 `/data/environment` 确认 `debug.data_provider` 为 `GrpcDataProvider`，
再从 `/data/plugin/scalars/scalars` 核对最新训练 step 持续增长。
首次启动仍需导入历史事件，但采用 Rust 后端解析；不承诺任何数据规模都能瞬时完成。
升级 TensorBoard 或 Rust 数据服务后应重新运行回归和实际端口验证。

如需明确回退到 Python 读取器：

```bash
GMT_TB_LOAD_FAST=false bash /mnt/workspace/yanbo/src/gmt/dlc_scripts/tensorboard_580.sh
```

Python 回退模式使用 `--load_fast=false`，保留 EOF/CRC/I/O 故障后重开文件的逻辑。
同一条记录持续 60 秒无法读取才报 WARNING，之后每 300 秒提醒一次。
旧文件或目录消失不会使整个刷新线程退出。它的首次加载速度较慢，主要用于排障和回退。
以下独立 CRC32C 库只用于 Python 回退模式，不是 Rust 快速读取的依赖：

```bash
/mnt/workspace/yanbo/envs/gmt_newton/bin/python -m pip install \
  --no-deps --only-binary=:all: \
  --target /mnt/workspace/yanbo/src/gmt/dlc_scripts/_tensorboard_deps \
  google-crc32c==1.9.0
```
