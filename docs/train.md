# GMT 训练启动说明

更新日期：2026-10-31。以当前仓库的任务注册、训练入口和 runner 实现为准。
本文列出全部 **12 个注册任务**，并分别提供本地与 DSW 580 的命令。
各命令应单独选择执行，不要把整份文档作为脚本运行。

文档校验：12 个任务均有本地和服务器命令，33 个 Bash 代码块通过语法检查；
5 个 SuperMimic 本地训练示例追加 `--check` 后均通过配置检查，输出确认未启动仿真。
这不代表所有任务都已完成 GPU 训练或显存容量验证。

## 1. 路径、环境与保存位置

- 本地仓库：`/home/yanbo/work/code/crc/gmt`。
- 本地 Python：`/home/yanbo/miniconda3/envs/gmt_newton/bin/python`。
- 580 运行副本：`/opt/yanbo/gmt`。
- 580 Python：`/mnt/workspace/yanbo/envs/gmt_newton/bin/python`。
- 统一入口：`scripts/train.py`，内部转入 `scripts/rsl_rl/train.py`，按任务选择 PPO 或 SuperMimic runner。
- Sonic v1 的数据索引、有限动作池与 DLC 多节点启动见 [sonic_v1_dlc.md](sonic_v1_dlc.md)。
- 本地输出：`/home/yanbo/work/code/crc/gmt/logs/rsl_rl/<experiment>/<时间戳>_<run_name>/`。
- 580 输出：`/mnt/workspace/yanbo/src/gmt/logs/rsl_rl/<experiment>/<时间戳>_<run_name>/`。

训练入口自动根据仓库位置解析日志根目录，不需要手动切换权重保存参数。
580 的 `logs` 和 `data` 是指向 CPFS 的符号链接；启动前会检查挂载与链接。
`--motion_file ./data` 等相对路径仍相对终端工作目录解释，所以每条命令都先 `cd` 到仓库根目录。
使用完整 Python 路径可避免误用其他 Conda 环境；前提是相应机器已准备好 GMT/IsaacLab 依赖。

本地修改完成后，在本地同步；不要进入服务器临时修改代码：

```bash
cd /home/yanbo/work/code/crc/gmt
bash tools/sync_dsw.sh --dry-run
bash tools/sync_dsw.sh
bash tools/sync_dsw.sh --verify
```

同步脚本只更新代码及当前提交的浅 Git 历史，不同步 `data/`、日志和权重。
正在训练时脚本会拒绝更新；先等待 checkpoint 保存并停止训练，再同步和续训。
服务器仅保留当前提交，本地保留完整历史；日志仍保存 commit、分支、Git 状态和 diff。
要重现未跟踪新文件的完整内容，应先在本地提交后同步，因为 Git diff 不包含未跟踪文件的正文。
迁移和存储细节见 [DSW 私有运行副本](../docs/dsw_private_runtime.md)。

## 2. 你这条 8 卡续训命令的每个参数

在 580 上执行：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/train.py --task Tracking-Flat-A3U-Sonic-v0 \
  --num_envs 8192 --motion_file ./data --distributed --viz none \
  --logger tensorboard --run_name a3u_gmt_8gpu \
  --resume --load_run 2026-10-31_02-23-52_a3u_gmt_8gpu \
  --checkpoint model_7000.pt --max_iterations 93000 \
  agent.algorithm.optimize_input_grad=true \
  agent.algorithm.batch_finite_checks=true \
  agent.algorithm.prune_unused_buffers=true

--motion_file 支持./source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/a3u/motion_sets/v1_v2/config.yaml

```

- `GMT_VALIDATE_FINITE=1`：GMT 自定义的 PPO 数值检查开关，检查观察、奖励、动作、损失、策略参数等是否含 NaN/Inf。它有额外开销，不是加速开关，也不会自动修复坏数据。当前 A3U Sonic 配置还设置了 `discard_nonfinite_rollouts=True`，因此即使不写这个环境变量，相关检查仍会启用；采样阶段的异常可按现有机制丢弃重采样，其他阶段仍可能报错退出。该环境变量不是所有 SuperMimic 数值检查的总开关。
- `OMP_NUM_THREADS=1`：将 OpenMP 并行区域的最大线程数设为 1，多训练进程下可减少 CPU 线程争抢。它不是 GPU 线程数，也不意味着整个进程只能使用一个 CPU 线程；其他线程池有各自的设置，`MKL_NUM_THREADS` 对 MKL 优先。
- `/mnt/workspace/yanbo/envs/gmt_newton/bin/python`：明确使用服务器上的 `gmt_newton` 环境。
- `-m torch.distributed.run`：以 Python 模块方式启动 PyTorch 分布式启动器，相当于使用这个环境的 `torchrun`。
- `--standalone`：使用单机自包含的进程会合服务，自动处理本机 rendezvous 配置，无需手工指定主节点地址和端口；不表示“只使用一张 GPU”。
- `--nnodes=1`：只使用一台机器；这里就是 580 实例。
- `--nproc_per_node=8`：这台机器启动 8 个训练 worker。当前代码每个 worker 使用一张 GPU，所以需要 8 张可用 GPU；不是启动 8 个互不相关的实验。
- `scripts/train.py`：每个 worker 执行的 GMT 公共训练入口。它前面的参数由分布式启动器解析，后面的参数传给 GMT。
- `--task Tracking-Flat-A3U-Sonic-v0`：选择 A3U 平地 Sonic/PPO 动作跟踪任务，决定机器人、环境、奖励和算法配置。
- `--num_envs 8192`：每个 worker 的并行仿真环境数。这里每卡 8192，总计 `8192 × 8 = 65536` 个环境，不是全机总共 8192。当前该任务每轮采样 24 步，全局每轮约 `65536 × 24 = 1572864` 条环境转移。
- `--motion_file ./data`：从当前仓库的 `data` 目录载入动作库。该入口支持文件或目录；目录会按加载器规则扫描动作文件，存在 `config.yaml` 时按其配置选取。580 上这个目录实际指向 CPFS。
- `--distributed`：告诉 GMT 启用分布式设备与种子配置；各 worker 按 rank 使用 GPU。它和 `--nproc_per_node` 分别属于 GMT 与启动器，不能互相替代。
- `--viz none`：不启动交互式可视化窗口，适合无桌面的服务器。它不改变任务算法，也不会关闭地形任务所需的内部感知计算。
- `--logger tensorboard`：将训练指标写入 TensorBoard event 文件；此参数不会启动 TensorBoard 网页服务。
- `--run_name a3u_gmt_8gpu_private_resume`：本次新运行目录的名称后缀。实际目录还会带时间戳，不是要加载的旧目录名。
- `--resume`：进入恢复模式，加载选定 checkpoint 中的模型、优化器、归一化和迭代状态。不是只载入 Actor 权重；仿真仍会重新初始化，不保证与不中断训练逐位一致。
- `--load_run 2026-10-31_02-23-52_a3u_gmt_8gpu`：选择 `a3u_flat_sonic` 实验目录下的旧运行目录。恢复来源与新日志目录相互独立。
- `--checkpoint model_7000.pt`：在选定旧运行目录下加载这个文件；文件名应对应实际已保存的 checkpoint。
- `--max_iterations 93000`：对当前 PPO runner 表示这一次再执行 93000 轮。它读取 checkpoint 内的 `iter=7000`，循环范围是 `7000 <= it < 100000`，即日志编号 7000～99999；不是把总目标设置成 93000，也不是每张 GPU 各跑一套独立轮数。
- 行末 `\`：Bash 续行符，把多行拼成一条命令；反斜杠后面不要再加空格或注释。最前面的两个 `NAME=value` 只作用于这次命令及其子进程，不会永久设置终端环境。

`torchrun` 参数参见 [PyTorch 2.11 分布式启动说明](https://docs.pytorch.org/docs/2.11/elastic/run.html)；
线程变量参见 [PyTorch 2.11 线程环境变量](https://docs.pytorch.org/docs/2.11/threading_environment_variables.html)。
GMT 参数以本仓库代码为准。

## 3. 各任务从头训练

除第 2 节和第 4 节外，下列命令均不带 `--resume`，表示从头开始。
环境数是示例起点，不是每种任务、每张卡都已验证的最佳配置；显存不足时先减小 `--num_envs`。
A3U Sonic 的 580 命令沿用已验证的 8 卡 × 8192 环境规模。
全部 5 个 SuperMimic 任务当前仅支持单进程，不要加 `--distributed` 或用 8 进程 `torchrun` 启动。
这些任务默认使用 GPU replay、Inductor 编译和 BF16，首次编译时间不代表稳定迭代速度；只减小环境数不会自动减小全部学习 batch。

本节的 A3U 数据路径使用现有 `data/`；地形任务先使用已存在的 `data/lafan1/walk1_subject1.npz`。
G1/SMPL 的动作必须匹配相应机器人及关节、刚体布局，不能直接把 A3U 的整个 `data/` 目录交给它们。

### 3.1. A3U 平地 Sonic/PPO

任务 ID：`Tracking-Flat-A3U-Sonic-v0`。默认实验目录：`a3u_flat_sonic`。

现有 A3U 8 卡训练使用的任务。普通动作跟踪，不是独立的跌倒恢复任务。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file ./data \
  --num_envs 4096 --max_iterations 100000 --device cuda:0 \
  --logger tensorboard --run_name a3u_sonic_local --viz none
```

580（8 卡）：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/train.py --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file ./data \
  --num_envs 8192 --max_iterations 100000 --distributed \
  --logger tensorboard --run_name a3u_sonic_580 --viz none
```

### 3.2. A3U 原版 SuperMimic 平地

任务 ID：`Tracking-Flat-A3U-SuperMimic-v0`。默认实验目录：`a3u_flat_supermimic`。

原版 SuperMimic 协议，与名称中带 `-gmt-` 的任务有独立配置和 checkpoint。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-v0 \
  --motion_file ./data \
  --num_envs 256 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_supermimic_flat_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-v0 \
  --motion_file ./data \
  --num_envs 1024 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_supermimic_flat_580 --viz none
```

### 3.3. A3U 原版 SuperMimic 地形

任务 ID：`Tracking-Terrain-A3U-SuperMimic-v0`。默认实验目录：`a3u_depth_supermimic`。

带深度感知的地形任务。先使用行走动作；不要把平地全动作库的适用性直接推广到地形任务。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Terrain-A3U-SuperMimic-v0 \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 64 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_supermimic_terrain_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Terrain-A3U-SuperMimic-v0 \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 256 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_supermimic_terrain_580 --viz none
```

### 3.4. A3U GMT SuperMimic 平地

任务 ID：`Tracking-Flat-A3U-SuperMimic-gmt-v0`。默认实验目录：`a3u_flat_supermimic_gmt`。

GMT 策略协议的普通平地跟踪任务，使用当前被动足模型；与下面的跌倒恢复任务分开训练。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file ./data \
  --num_envs 4096 --max_iterations 120000 \
  --logger tensorboard --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file ./data \
  --num_envs 1024 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_gmt_flat_580 --viz none
```

### 3.5. A3U GMT SuperMimic 跌倒恢复

任务 ID：`Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0`。默认实验目录：`a3u_flat_supermimic_gmt_fall_recovery`。

独立的跌倒恢复任务，不能将普通 Flat-GMT 的 checkpoint 当作同任务严格续训。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0 \
  --motion_file ./data \
  --num_envs 256 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_gmt_fall_recovery_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0 \
  --motion_file ./data \
  --num_envs 1024 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_gmt_fall_recovery_580 --viz none
```

### 3.6. A3U GMT SuperMimic 地形

任务 ID：`Tracking-Terrain-A3U-SuperMimic-gmt-v0`。默认实验目录：`a3u_depth_supermimic_gmt`。

GMT 协议的地形任务，感知与策略联合训练；当前配置不接受 `agent.flat_checkpoint`，续训应使用自身 checkpoint。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Terrain-A3U-SuperMimic-gmt-v0 \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 64 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_gmt_terrain_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Terrain-A3U-SuperMimic-gmt-v0 \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 256 --max_iterations 320000 --device cuda:0 \
  --logger tensorboard --run_name a3u_gmt_terrain_580 --viz none
```

### G1 任务的数据前提

下面 3 个 G1 任务均已注册，URDF 路径是
`source/whole_body_tracking/whole_body_tracking/assets/unitree_description/urdf/g1/main.urdf`。
必须另外提供 G1 对应的动作文件，当前文档没有把任何 A3U 数据冒充为 G1 数据。
先在要训练的机器上设置实际存在的路径；580 可放在自己的 CPFS 数据目录，然后只读取它：

```bash
# 将等号后改为这台机器上实际存在的 G1 动作文件。
GMT_G1_MOTION=/absolute/path/to/g1_motion.npz
test -f "$GMT_G1_MOTION"
```

下面按单卡提供两个环境的启动模板；本次只核对注册和入口，没有验证这些任务的实际训练。
三个任务的默认实验名均为 `g1_flat`，命令显式覆盖为不同名称，避免默认续训时选到其他变体。

### 3.7. G1 基础平地跟踪

任务 ID：`Tracking-Flat-G1-v0`。本文命令的实验目录：`g1_flat`。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file "${GMT_G1_MOTION:?请先设置该机器的G1动作文件路径}" \
  --num_envs 1024 --max_iterations 30000 --device cuda:0 \
  --experiment_name g1_flat \
  --logger tensorboard --run_name g1_flat_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-G1-v0 \
  --motion_file "${GMT_G1_MOTION:?请先设置该机器的G1动作文件路径}" \
  --num_envs 4096 --max_iterations 30000 --device cuda:0 \
  --experiment_name g1_flat \
  --logger tensorboard --run_name g1_flat_580 --viz none
```

### 3.8. G1 去掉部分状态估计输入

任务 ID：`Tracking-Flat-G1-Wo-State-Estimation-v0`。本文命令的实验目录：`g1_flat_wo_state_estimation`。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-G1-Wo-State-Estimation-v0 \
  --motion_file "${GMT_G1_MOTION:?请先设置该机器的G1动作文件路径}" \
  --num_envs 1024 --max_iterations 30000 --device cuda:0 \
  --experiment_name g1_flat_wo_state_estimation \
  --logger tensorboard --run_name g1_wo_state_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-G1-Wo-State-Estimation-v0 \
  --motion_file "${GMT_G1_MOTION:?请先设置该机器的G1动作文件路径}" \
  --num_envs 4096 --max_iterations 30000 --device cuda:0 \
  --experiment_name g1_flat_wo_state_estimation \
  --logger tensorboard --run_name g1_wo_state_580 --viz none
```

### 3.9. G1 低控制频率

任务 ID：`Tracking-Flat-G1-Low-Freq-v0`。本文命令的实验目录：`g1_flat_low_freq`。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-G1-Low-Freq-v0 \
  --motion_file "${GMT_G1_MOTION:?请先设置该机器的G1动作文件路径}" \
  --num_envs 1024 --max_iterations 30000 --device cuda:0 \
  --experiment_name g1_flat_low_freq \
  --logger tensorboard --run_name g1_low_freq_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-G1-Low-Freq-v0 \
  --motion_file "${GMT_G1_MOTION:?请先设置该机器的G1动作文件路径}" \
  --num_envs 4096 --max_iterations 30000 --device cuda:0 \
  --experiment_name g1_flat_low_freq \
  --logger tensorboard --run_name g1_low_freq_580 --viz none
```

### Humanoid/SMPL 任务的资产前提

下面 3 个任务已注册，但检查时本地仓库缺少全部以下文件，因此命令是**补齐资产后的启动模板**，当前不能直接训练：

- `source/whole_body_tracking/whole_body_tracking/assets/smpl/smpl_humanoid.usda`
- `source/whole_body_tracking/whole_body_tracking/assets/smpl/motions/walk.npz`
- `source/whole_body_tracking/whole_body_tracking/assets/smpl/motions/walk_back.npz`
- `source/whole_body_tracking/whole_body_tracking/assets/smpl/motions/walk_box.npz`

需要同时准备模型引用的依赖资产和匹配的 SMPL 动作。先放入本地对应位置，再通过同步脚本发送到 580；
本文不创建这些缺失文件，也没有对这 3 个任务做实际仿真训练验证。
三者默认实验名均为 `humanoid_flat`，以下显式分开实验目录。命令省略 `--motion_file`，使用各任务注册配置中的默认文件。

### 3.10. Humanoid 向前行走

任务 ID：`Tracking-Flat-Walk-Humanoid-v0`。默认动作：`smpl/motions/walk.npz`；本文命令的实验目录：`humanoid_walk`。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-Walk-Humanoid-v0 \
  --num_envs 1024 --max_iterations 5000 --device cuda:0 \
  --experiment_name humanoid_walk \
  --logger tensorboard --run_name humanoid_walk_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-Walk-Humanoid-v0 \
  --num_envs 4096 --max_iterations 5000 --device cuda:0 \
  --experiment_name humanoid_walk \
  --logger tensorboard --run_name humanoid_walk_580 --viz none
```

### 3.11. Humanoid 向后行走

任务 ID：`Tracking-Flat-WalkBack-Humanoid-v0`。默认动作：`smpl/motions/walk_back.npz`；本文命令的实验目录：`humanoid_walk_back`。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-WalkBack-Humanoid-v0 \
  --num_envs 1024 --max_iterations 5000 --device cuda:0 \
  --experiment_name humanoid_walk_back \
  --logger tensorboard --run_name humanoid_walk_back_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-WalkBack-Humanoid-v0 \
  --num_envs 4096 --max_iterations 5000 --device cuda:0 \
  --experiment_name humanoid_walk_back \
  --logger tensorboard --run_name humanoid_walk_back_580 --viz none
```

### 3.12. Humanoid WalkBox 动作跟踪

任务 ID：`Tracking-Flat-WalkBox-Humanoid-v0`。默认动作：`smpl/motions/walk_box.npz`；本文命令的实验目录：`humanoid_walk_box`。

本地（单卡）：

```bash
cd /home/yanbo/work/code/crc/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-WalkBox-Humanoid-v0 \
  --num_envs 1024 --max_iterations 5000 --device cuda:0 \
  --experiment_name humanoid_walk_box \
  --logger tensorboard --run_name humanoid_walk_box_local --viz none
```

580（单卡）：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-WalkBox-Humanoid-v0 \
  --num_envs 4096 --max_iterations 5000 --device cuda:0 \
  --experiment_name humanoid_walk_box \
  --logger tensorboard --run_name humanoid_walk_box_580 --viz none
```

## 4. 续训规则

### PPO：本次追加轮数

A3U Sonic、G1、Humanoid 都通过当前 PPO runner 训练。给第 3 节对应命令追加：

```bash
--resume --load_run '旧运行目录名' --checkpoint model_7000.pt
```

上面的片段是参数，不是单独执行的 shell 命令。将原命令的 `--max_iterations` 改成本次追加轮数。
恢复从 checkpoint 内的迭代值开始，不只看文件名；例如 `iter=7000` 且追加 `93000`，
日志到 `99999/100000` 后结束。A3U 的完整 580 命令见第 2 节。
本地续训使用本地 Python 和单卡入口，检查点需要事先存在于本地相同实验目录下；本地不会自动访问服务器 CPFS。

续训保持相同任务、机器人、动作库、网络结构和关键训练配置。
这里的 `--load_run` 是 `<experiment>/` 下的运行子目录，不是日志根目录；
如果从头训练时用了 `--experiment_name`，续训也要使用同一个实验名。
`--run_name` 可以换新名字，它决定本次新的日志目录，恢复不会覆盖旧运行目录。

### SuperMimic：总目标轮数

全部 5 个 SuperMimic 任务通过 `while iteration < max_iterations` 训练。
例如从第 7000 轮恢复，并希望最终达到 320000，应使用 `--max_iterations 320000`，
而不是像 PPO 那样填写剩余轮数。

580 普通 Flat-GMT 的完整示例（将旧目录和 checkpoint 改为该任务实际已保存的值）：

```bash
cd /opt/yanbo/gmt
OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file ./data --num_envs 1024 --device cuda:0 \
  --resume --load_run '旧Flat-GMT运行目录名' --checkpoint model_7000.pt \
  --max_iterations 320000 --logger tensorboard \
  --run_name a3u_gmt_flat_resume --viz none
```

本地恢复时用对应本地命令替换 Python、工作目录，并使用原实验的训练配置和本地 checkpoint。
SuperMimic 会校验 checkpoint 与任务、网络及相关配置的兼容性；普通平地、跌倒恢复、地形、原版和 GMT 版不能任意互换。
仿真环境与 replay 会重新采集，不保证恢复后的轨迹与从未中断时完全一致。

## 5. 参数检查、查看日志与停止

5 个 SuperMimic 任务支持在上述训练命令中追加 `--check`，仅检查配置，不启动仿真或学习。例如：

```bash
cd /home/yanbo/work/code/crc/gmt
/home/yanbo/miniconda3/envs/gmt_newton/bin/python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file ./data --num_envs 256 --device cuda:0 --viz none --check
```

配置检查通过不等于实际 GPU 训练通过，也不会完整检验全部数据数值。
A3U Sonic、G1、Humanoid 的训练入口不支持 `--check`；它们可以用 `--help` 查看 CLI，
或者在确实需要运行仿真时另做小规模短测。

TensorBoard 只读现有日志，不需要再次启动训练。在本地查看本地训练：

```bash
/home/yanbo/miniconda3/envs/gmt_newton/bin/tensorboard \
  --logdir /home/yanbo/work/code/crc/gmt/logs/rsl_rl --port 6006
```

查看 580 训练时，在服务器启动服务：

```bash
/mnt/workspace/yanbo/envs/gmt_newton/bin/tensorboard \
  --logdir /mnt/workspace/yanbo/src/gmt/logs/rsl_rl --host 127.0.0.1 --port 6006
```

再在本地另一个终端建立隧道，浏览器打开 `http://127.0.0.1:16006`：

```bash
ssh -N -L 16006:127.0.0.1:6006 dsw-580
```

前台训练用 `Ctrl+C` 停止。当前入口中断时不保证额外保存最终 checkpoint，
以磁盘上已经完整写出的文件为准。A3U Sonic 默认每 500 轮保存一次，
G1 默认每 500 轮、Humanoid 每 50 轮、SuperMimic 每 1000 轮保存；可用 `agent.save_interval=...` 覆盖，
但更频繁保存及模型导出会增加耗时。`--run_name` 不会让进程脱离 SSH 后台运行；长任务可在已有 tmux 会话中执行。

## 6. PPO 执行优化开关

A3U Sonic 的训练命令支持以下 Hydra 参数。它们默认均为 `false`，
可以独立开启；普通启动命令的训练路径保持原样：

```bash
agent.algorithm.optimize_input_grad=true \
agent.algorithm.batch_finite_checks=true \
agent.algorithm.prune_unused_buffers=true
```

这是追加到训练命令末尾的参数片段，不是单独执行的命令。本地和 580 使用相同写法。

- `optimize_input_grad`：输入梯度惩罚不启用时，省去输入副本和输入梯度计算；
  输入梯度惩罚需要求导时自动保留原路径。
- `batch_finite_checks`：在 GPU 上汇总有限值检查，正常情况每组只读回一次结果；
  检测到异常后仍逐项定位。日志 loss 在 GPU 上用双精度累加，再统一读回，
  保持原 Python 浮点累计精度。跨卡异常处理、value-loss 守卫和 std 限幅继续执行。
- `prune_unused_buffers`：不分配未使用的 next-critic 缓存；重建与循环一致性损失
  都关闭时，不分配 clean-command 缓存，并对已核实不消耗随机数的重复观察省去计算。
  启用相关辅助损失后自动保留 clean-command。下一步 critic 观察计算与归一化继续执行。

580 的对照使用 `Tracking-Flat-A3U-Sonic-v0`、8 卡、每卡 8192 环境和完整动作库。
这些开关的任务覆盖范围与实测结果见 [2026-10-31 性能实验](performance_20261031.md)。
其他任务可以维持默认配置；这里的 A3U 测量结果不能直接外推到其他算法和网络。

`env.sim.use_newton_actuators=true` 暂不作为等价加速项推荐：完整控制步 CUDA Graph
会改变当前实现的关节加速度与接触历史更新频率，固定动作对照已发现奖励差异。

## 7. 代码依据与相关文档

- 公共入口与恢复路径：`scripts/train.py`、`scripts/rsl_rl/train.py`、`scripts/rsl_rl/cli_args.py`。
- 日志路径适配：`scripts/_bootstrap.py`。
- 任务注册：`source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/{a3u,g1,humanoid}/__init__.py`，以及 `tasks/supermimic/__init__.py`。
- PPO 迭代与有限值检查：`source/whole_body_tracking/whole_body_tracking/rsl_rl/runners/on_policy_runner.py`。
- SuperMimic 迭代：`source/whole_body_tracking/whole_body_tracking/supermimic/runner.py`。
- [A3U Sonic 训练](../docs/a3u_training.md)、[原版 SuperMimic](../docs/a3u_supermimic.md)、[原版地形任务](../docs/a3u_supermimic_depth.md)、[GMT 版任务](../docs/a3u_supermimic_gmt.md)。
