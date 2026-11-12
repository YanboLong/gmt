# A3U Sonic v1：动作池与 DLC 多节点训练

任务 ID：`Tracking-Flat-A3U-Sonic-v1`。统一训练入口仍为 `scripts/train.py`。
任务注册文件 `source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/a3u/__init__.py`
中有 v0/v1 对比注释。

## 数据与训练行为

- v0：每个 rank 全量加载选中动作，训练中不换池。
- v1：先建立 CPU 元数据目录，只加载本 rank 的动作池；默认最多 1,024 条、1,000,000 帧，
  每 500 次完成的训练迭代换池。各 rank 在两次 rollout 之间同步，换池后重置全部环境和策略状态。
- 保持 v0 的机器人、物理、观测、奖励、Sonic 网络和 PPO 超参数。
  参考数据仍是 GMT 的六组预计算数组，不引入 S0 的 PKL/FK、SMPL 或 v2_hybrid 困难动作重放。
- 数据池规划移植自 `LHM-Robot/S0/gear_sonic/utils/motion_lib/motion_pool_rotation.py`：
  按数据集分层配额、共享种子固定打乱、按全局 rank/epoch 推进游标。
  大数据集在环绕前不重复；数据集较小时允许跨 rank 重叠，同一 rank 内不重复。
- 帧数预算使用各数据集最长动作计算固定保守配额，避免简单截断导致尾部动作永远不被加载。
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
- clip/bin 自适应统计随换池重置，`global_sim_step` 保持连续，不重新进入 warmup。
  checkpoint 保存下一次迭代号及共享池配置，恢复时校验索引、world size、种子和预算，
  再为每个 rank 重建各自的池。不是随机数、环境和采样统计的逐位恢复。

## 580 现有路径

2026-11-12 只读核对：

- 数据：`/mnt/workspace/yanbo/src/gmt/data/{v1-1105,v2-1105,v3-1724}`。
- 运行仓库：`/opt/yanbo/gmt`，其 `data`、`logs` 链接到 CPFS。
- Python：`/mnt/workspace/yanbo/envs/gmt_newton/bin/python`。

`config/a3u/motion_sets/dlc_all.yaml` 已选择这三个数据版本，包含 v3 目录下实际存在的子目录。
新增/删除动作或修改数据后应重新生成索引；训练期间将索引和数据视为不可变快照。
加载驻留动作时检查文件大小、实际帧数/FPS和数组合法性，索引摘要不等价于全库内容校验和。

以下命令需要先在用于 DLC 的代码副本中部署本次更改；不会由启动脚本自动覆盖 580 上正在训练的代码。
先在挂载同一 CPFS 的实例上制作一次索引，不要让每个 DLC worker 重复制作：

```bash
cd /opt/yanbo/gmt
/mnt/workspace/yanbo/envs/gmt_newton/bin/python tools/build_motion_index.py \
  config/a3u/motion_sets/dlc_all.yaml \
  --output /mnt/workspace/yanbo/src/gmt/motion_indexes/a3u_all.json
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
例如 DLC 配置 2 节点、每节点 8 卡，在每个节点运行相同命令：

```bash
/mnt/workspace/yanbo/envs/gmt_newton/bin/python /opt/yanbo/gmt/scripts/train_dlc.py \
  --nproc-per-node 8 \
  --log-root /mnt/workspace/yanbo/src/gmt/logs/rsl_rl \
  -- \
  --motion_file /mnt/workspace/yanbo/src/gmt/motion_indexes/a3u_all.json \
  --num_envs 4096 --max_iterations 100000 --run_name a3u_sonic_v1_dlc \
  --viz none \
  env.commands.motion.max_motions_per_rank=1024 \
  env.commands.motion.max_frames_per_rank=1000000 \
  env.commands.motion.pool_interval_iterations=500 \
  env.commands.motion.load_stagger_seconds=2
```

任务默认就是 Sonic v1；也可显式传 `--task Tracking-Flat-A3U-Sonic-v1`。
`--num_envs` 是每个 GPU 进程的环境数；2×8 卡、每卡 4096 环境合计 65,536 环境。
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
若调整节点数、池预算或数据索引，需明确开始新实验，不可当作相同训练的无缝恢复。

NCCL/eRDMA 网卡与插件设置取决于实际 DLC 资源和镜像，启动器继承平台提供的设置，
不硬编码 HCA、网卡名，不自动禁用 IB。如需卡隔离，可沿用 `GMT_DIST_PHYSICAL_GPUS=0,1,...`，
列表长度必须等于本节点进程数，各节点按本机 GPU 编号设置。

## 验证范围

CPU 测试覆盖真实 NPZ 的索引/加载/换池、帧数预算、跨 rank 覆盖、恢复配置、
两进程 Gloo 同步及单 rank 数据损坏时的错误传播，另有训练循环换池边界与 DLC 参数转换测试。
未在 DLC 上启动训练；GPU NCCL/eRDMA、镜像启动和真实仿真吞吐仍需部署后的多节点 smoke run 验证。
