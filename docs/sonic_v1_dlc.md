# A3U Sonic v1：当前 DLC 训练流程

任务 ID：`Tracking-Flat-A3U-Sonic-v1`。本文描述当前 `s0_native` 默认策略；
早期每 500 轮替换约 25% 的 `coverage` 策略仍在代码中，但不由当前启动脚本启用。
入口为 `dlc_scripts/launch_a3u_sonic_v1.sh` → `scripts/train_dlc.py` → `scripts/train.py`。
本地提交不会自动同步共享代码目录，也不会改变正在运行的进程。

## 数据与采样

只维护 `config/a3u/data.yaml`：公共索引、选中的目录、版本/子目录/类别权重都由它定义。
通过 `GMT_DATA_CONFIG` 选择另一份实验 YAML。`GMT_MOTION_INDEX` 和
`GMT_SAMPLING_CONFIG` 已停用，残留这些变量会报错，不会静默采用旧配置。

当前默认索引是 `/mnt/workspace/yanbo/src/gmt/data/a3u_all.json`，选中 v1-1105、
v2-1105、v3-1724、v4-1117、v5-1125、v6-1126；v1～v5 各 19%，v6 为 5%。
截至 2026-11-26 的 580 索引共 374,318 条、约 847.09 小时。后续数据规模以实际索引为准。
目录层 `directory_weights: {}`、类别层 `category_weights: null` 默认关闭。
修改权重不重新扫描 NPZ；新增/删除/改写数据需要更新公共索引。运行中不热更新配置。

- v0：每张卡加载选中的全量动作，不换池。
- v1：每卡独立、有放回地从全库抽池；最多 1,024 个抽样槽位，驻留帧预算 4,000,000。
  同一动作重复抽中时只加载一次，以重复次数保留抽样质量；帧预算可能进一步降低槽位数。
- 全库抽池使用 S0 的 50 帧分段失败/访问统计、长度修正和 10% 均匀混合，默认每 200 次
  PPO 更新跨卡同步。每 250 次 PPO 更新重新抽池，间隔可配置；没有确定的全库覆盖周期。
- 池内保留 GMT 的跟踪误差、存活率、难度公式和 warmup/ramp，再施加分组权重；
  抽中 bin 后在合法区间随机起步，不加四秒回退。
- 换池发生在完整 rollout/PPO 更新之间，结算已执行统计，重载动作并重置全部环境；
  actor、critic、command 观测和历史同步刷新。人工截断不作为失败或正常结束回合统计。
- S0 全库统计与 GMT 池内缓存分别维护。critic 归一化在 rollout/PPO 内固定，成功更新后
  跨卡合并新统计；当前 native 策略不再按覆盖轮数冻结。Sonic actor 仍使用 Identity。

版本 → 子目录 → 类别 → 动作 → GMT bin → 随机帧，各层规则见
[统一数据配置](../config/a3u/README.md)。目标份额不等于每池精确条数或最终训练时长份额。
子目录在父组预算内归一；类别权重偏向整条动作，抽中动作后仍可能从其他类别帧起步。
启用类别层前需要与当前数据匹配的分类清单，不能直接使用归档的旧分类结果。

## Checkpoint 保存与恢复

默认 `agent.save_interval=500`，训练结束也尝试保存。每次恢复点为一个普通目录：

```text
logs/rsl_rl/a3u_flat_sonic_v1/<run>/
  model_79000/
    model_79000.pt       # actor/critic、优化器、归一化、下一次迭代及池契约
    complete.json        # 成员列表、大小、SHA256
    native_base.pt.gz     # 全库采样统计公共基线
    rank_00000.pt.gz      # 各卡无损采样状态
    ...
    rank_00031.pt.gz
  exported/              # 最近一组 ONNX/RKNN，与模型目录分开
  motion_pools/          # 索引快照、各 rank 换池记录
```

先写 `pending-model_.../`，32 卡共同确认文件写入成功，再原子发布整个 `model_N/`。
任何卡磁盘空间不足或配额耗尽，全体跳过本次保存；上一个完整恢复点保留。
空间恢复后自动补存当前状态。默认每 5 轮尝试补存，写盘故障退避 30 秒，并预留 2 GiB。
不自动删除旧 checkpoint；空间不足期间若进程再次退出，未保存的更新仍会丢失。

保存模型成功后，rank 0 才执行 ONNX 和独立 CPU 子进程 RKNN 导出。
`GMT_RKNN_PYTHON` 指向独立转换环境；导出失败不取消已完成的模型恢复点。
导出物对应的 checkpoint 看 `exported/rknn_manifest.json`，不能只凭固定文件名判断版本。

续训检查恢复点文件完整性、模型结构及分布式卡数，再判断采样配置是否兼容：

- 数据、权重、池参数等一致：恢复模型、优化器、学习率、归一化、轮数，以及每卡池名单、
  重复次数、抽池 RNG、S0 全库统计、GMT 缓存和调度状态。仿真现场不在 checkpoint 中，环境会重置。
- 数据/权重/采样配置变化：仍恢复学习状态和轮数，但重建动作池与采样统计。
  当前没有按动作身份迁移新增数据前统计的功能；更换数据不会被误称为完整采样恢复。
- 仅裁剪 NPZ 的非训练字段：经过离线保留字段校验并记录 `training_identity` 后，可保留原采样身份。
  这不适用于新增动作、路径重命名、改变帧数/顺序或改变采样权重。
- 同配置恢复缺文件、损坏或解码错误会报错；不会用静默重置统计掩盖损坏。

复制完整恢复点时复制整个 `model_N/`；只有主 `.pt` 足够评估/导出，但不够恢复各卡采样状态。
`GMT_CHECKPOINT=model_79000` 和 `model_79000.pt` 都支持。v1 完成 model_79000 后从 79001 继续。
文件布局、旧格式转换及指纹详见 [checkpoint v2](checkpoint_v2.md)。

## DLC 资源与启动参数

DLC 控制台设置 4 节点 × 8 GPU；每节点执行同一条命令。入口的 `WORLD_SIZE`/`RANK`
表示节点数/编号，`NPROC_PER_NODE` 表示每节点卡数，`MASTER_ADDR`/`MASTER_PORT` 由平台提供。
脚本转换成 torchrun 启动参数，训练子进程的 WORLD_SIZE 才是 32。
每卡 12,288 环境，总计 393,216 环境；命令本身不会申请或修改 DLC 资源。

CPFS 保持挂载 `/cpfs01/user/S0`，脚本检查并建立 `/mnt/workspace/yanbo` 兼容链接。
默认代码根是启动脚本所在仓库，`env -u GMT_CODE` 防止继承旧镜像路径。
现有环境镜像可复用，但共享副本必须已经包含想运行的代码；本地 commit 不等于远端部署。

常用环境变量：

- `GMT_NUM_ENVS=12288`：每卡环境数。
- `GMT_POOL_INTERVAL_ITERATIONS=250`：换池间隔，单位是成功完成的 PPO 更新。
- `GMT_NATIVE_SYNC_INTERVAL_ITERATIONS=200`：全库采样统计同步间隔。
- `GMT_MAX_ITERATIONS=100000`：**普通模式为本次执行的更新数；自动恢复模式为累计总目标。**
- `GMT_DATA_CONFIG`：默认 `<代码目录>/config/a3u/data.yaml`，更换配置用绝对路径。
- `GMT_RUN_NAME=a3u_sonic_v1_nativepool`：普通模式时间戳后的名字；自动模式使用固定 run 名。
- `GMT_LOGGER=tensorboard`：也可选 `wandb`、`swanlab`，相应 SDK 和账号配置需在运行环境可用。
- `GMT_LOG_PROJECT_NAME`：W&B / SwanLab 项目名。
- `GMT_LOGS`：默认 `/cpfs01/user/S0/yanbo/src/gmt/logs/rsl_rl`，会再追加实验目录和 run。
- `GMT_DIST_TIMEOUT_SECONDS=7200`：此 shell 启动器的进程组超时；底层默认是 1800 秒。
- `GMT_PYTHON`：默认共享 `yanbo/envs/gmt_newton/bin/python`。
- `GMT_RKNN_PYTHON`：默认共享 `yanbo/miniconda3/envs/rknn/bin/python`，启动前检查 Toolkit 可用性。

在 shell 脚本末尾追加 Hydra 参数，例如 `agent.save_interval=250`、
`env.commands.motion.max_motions_per_rank=2048`、`env.commands.motion.max_frames_per_rank=6000000`。
这些参数覆盖脚本默认值；新增环境变量名不会自动成为参数，必须使用脚本已有入口。
NCCL/eRDMA 设置沿用平台环境，不硬编码网卡；torchrun 内部重启次数为 0，自动重试由 DLC 管理。

### 从头训练

```bash
env -u GMT_CODE -u GMT_RESUME_RUN -u GMT_CHECKPOINT -u GMT_AUTO_RESUME_RUN \
  GMT_AUTO_RESUME=0 \
  GMT_NUM_ENVS=12288 \
  GMT_POOL_INTERVAL_ITERATIONS=250 \
  GMT_MAX_ITERATIONS=100000 \
  GMT_RUN_NAME=a3u_v1_v1v6_fresh \
  GMT_LOGGER=tensorboard \
  bash /cpfs01/user/S0/yanbo/src/gmt/test_32_gpu/gmt-test02-20261117-nativepool-v1/dlc_scripts/launch_a3u_sonic_v1.sh
```

日志位于 `logs/rsl_rl/a3u_flat_sonic_v1/<时间戳>_a3u_v1_v1v6_fresh/`。
这条命令每次都是从头训练；若直接让 DLC 重试相同命令，也会从头开始。
当前自动恢复模式不支持在没有任何 checkpoint 时自动从头初始化。

### 指定 checkpoint 续训，并在之后的 DLC 重启时自动恢复

以下把旧 run 的 model_79000 作为首次启动的来源，在一个新固定 run 中续训到累计 100000 轮。
选择尚未使用的 `GMT_AUTO_RESUME_RUN` 名字，才能保证首次从指定模型开始。

```bash
env -u GMT_CODE \
  GMT_AUTO_RESUME=1 \
  GMT_AUTO_RESUME_RUN=2026-11-26_gmt_v1_v1v6_resume79000 \
  GMT_RESUME_RUN=2026-11-20_gmt_test02_storage_safe_resume26500 \
  GMT_CHECKPOINT=model_79000 \
  GMT_NUM_ENVS=12288 \
  GMT_POOL_INTERVAL_ITERATIONS=250 \
  GMT_MAX_ITERATIONS=100000 \
  GMT_LOGGER=tensorboard \
  bash /cpfs01/user/S0/yanbo/src/gmt/test_32_gpu/gmt-test02-20261117-nativepool-v1/dlc_scripts/launch_a3u_sonic_v1.sh
```

日志写入 `logs/rsl_rl/a3u_flat_sonic_v1/2026-11-26_gmt_v1_v1v6_resume79000/`。
优先选择这个固定目录中最新、完整且校验通过的 checkpoint，跳过损坏/未完成的新候选；
只有该目录无可用恢复点时，才使用 `GMT_RESUME_RUN` + `GMT_CHECKPOINT`。
因此保留来源变量不会在每次重启都回退到 79000。无可用来源时直接失败，不随机初始化模型。
不要让两个作业同时写同一固定 run。当前六版本 YAML 与旧四版本 checkpoint 不同，会重建采样统计。

如果只要普通续训而不自动选择新恢复点：设 `GMT_AUTO_RESUME=0`，并提供
`GMT_RESUME_RUN`、`GMT_CHECKPOINT`；它创建新的时间戳日志目录。
此时 `GMT_MAX_ITERATIONS=10000` 表示从恢复位置再执行 10000 次更新，而不是训练到第 10000 轮。

## 日志和写盘降级

主模型和主日志由 rank 0 写，各 rank 写自己的采样状态与换池记录。
每节点控制台镜像位于 `<GMT_LOGS>/_dlc_console/<MASTER_ADDR>/node_<RANK>.log`。
启动时记录机器人布局、实际控制参数、训练配置和数据快照，便于复现与部署核对。

TensorBoard、CSV、换池记录、导出等可选输出遇到 ENOSPC/EDQUOT 时暂停并告警，训练继续。
恢复后写后续数据，不无限缓存或补齐缺失日志。其他模型、权限、CUDA 和分布式错误不会被当作磁盘满吞掉。

- `GMT_STORAGE_RETRY_SECONDS=30`：可选写盘恢复探测/退避间隔。
- `GMT_STORAGE_RETRY_ITERATIONS=5`：待补存 checkpoint 的重试间隔。
- `GMT_STORAGE_RESERVE_GB=2`：空间预留量，保存前还估算一个完整 checkpoint 的空间需求。
- `Storage/current_iteration`、`Storage/last_saved_iteration`、`Storage/checkpoint_pending`：
  区分训练进度与最后成功落盘进度；空间不足时控制台仍输出这些信息。

TensorBoard 默认使用；SwanLab 的独立模式不会同时生成 tfevents，详细参数见
[SwanLab](swanlab.md)。W&B 仍可通过 `--logger wandb` 使用。
写盘保护和自动恢复细节见 [storage recovery](storage_recovery.md)。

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
