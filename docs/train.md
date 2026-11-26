# GMT 训练启动说明

更新日期：2026-11-26。A3U Sonic 当前统一入口为
`python scripts/train.py --config config/a3u/training.yaml`，DLC 使用相同配置。
第 2 节说明新实验配置、初始化和续训；后面的其他任务保留各自 CLI 模板。
各命令应单独选择执行，不要把整份文档作为脚本运行。配置检查通过不代表 GPU 训练通过。

## 1. 路径、环境与保存位置

- 本地仓库：`/home/yanbo/work/code/crc/gmt`。
- 本地 Python：`/home/yanbo/miniconda3/envs/gmt_newton/bin/python`。
- 580 当前 test03 副本：`/mnt/workspace/yanbo/src/gmt/test_32_gpu/gmt-test03-20261126-weights-init`。其他任务的历史示例使用 `/opt/yanbo/gmt`，执行前需确认该副本包含对应代码。
- 580 Python：`/mnt/workspace/yanbo/envs/gmt_newton/bin/python`。
- 统一入口：`scripts/train.py`，内部转入 `scripts/rsl_rl/train.py`，按任务选择 PPO 或 SuperMimic runner。
- Sonic v1 的数据索引、有限动作池与 DLC 多节点启动见 [sonic_v1_dlc.md](sonic_v1_dlc.md)。
- 本地输出：`/home/yanbo/work/code/crc/gmt/logs/rsl_rl/<experiment>/<时间戳>_<run_name>/`。
- 580 输出：`/mnt/workspace/yanbo/src/gmt/logs/rsl_rl/<experiment>/<时间戳>_<run_name>/`。

使用 `--config` 时，日志根由 YAML 的 `log_root` 或 `GMT_LOGS` 决定；未使用实验 YAML 的其他任务沿用仓库运行环境的路径规则。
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
独立发布目录携带短 Git 历史，并校验实际工作区文件、Git 状态与差异；本地保留完整历史。
正式复现实验仍建议先提交代码，日志同时记录 commit、分支、Git 状态和 diff。
迁移和存储细节见 [DSW 私有运行副本](../docs/dsw_private_runtime.md)。

## 2. A3U 单一实验配置

`config/a3u/training.yaml` 包含任务、run_name、seed、每卡环境数、总训练轮数、保存间隔、
logger、初始化/续训、动作池参数，以及内嵌的 `data` 索引与分层权重。完整字段见
[实验配置说明](../config/a3u/README.md)，不再单独维护 `data.yaml`。

```bash
# 仅查看解析配置，不启动模拟器或读取全库 NPZ。
python scripts/train.py --config config/a3u/training.yaml --print-config

# 使用上述实验配置启动。
python scripts/train.py --config config/a3u/training.yaml
```

默认配置是 test03：从 model_79000 的 actor/critic/归一化初始化，优化器、采样状态和轮数重新开始；
每卡 12288 环境，总目标 100000 轮，每 500 轮保存，每 250 轮换池，TensorBoard。
配置内数据、模型和日志路径属于 580；本地运行应先改成自己的可访问路径。

参数优先级是显式 CLI > GMT 环境变量 > YAML > task 默认值。例如：

```bash
GMT_NUM_ENVS=128 GMT_MAX_ITERATIONS=8 \
  python scripts/train.py --config config/a3u/training.yaml --print-config
```

`--print-config` 展示解析值，不能替代真实模型/数据/仿真检查。启动时在实际 run 内保存
`params/experiment.json`（解析配置、CLI、实际目录）及 `params/env.*`、`params/agent.*`（完整运行配置）。
少量任务差异可写入 `overrides`，例如 `agent.algorithm.learning_rate`。

三种启动方式由 YAML 明确区分：

- 随机初始化：`init_checkpoint: null` 且 `resume_run: null`。
- 父权重初始化：填写 `init_checkpoint`，`resume_run: null`；不恢复旧优化器、学习率、采样统计或轮数，也不额外开启学习率 warmup。
- 完整续训：`init_checkpoint: null`，`resume_run` 填已有实际 run 目录名，`checkpoint` 为 `latest` 或 `model_N`。

首次非续训启动自动加北京时间 `YYYY-MM-DD_HH-MM-SS`，完整续训复用原目录。
`max_iterations` 在此入口始终表示累计总目标。DLC 同一任务自动重启通过任务身份绑定恢复自己的 run，
新任务同名仍产生新时间戳；本地无稳定任务身份时不自动猜旧目录。
本地可显式设置 `GMT_LAUNCH_ID` 建立稳定绑定，或用 `resume_run` 恢复。

DLC 配置 4 节点 × 8 卡、保持 CPFS 挂载不变，使用已部署的 test03：

```bash
env -u GMT_CODE \
  bash /cpfs01/user/S0/yanbo/src/gmt/test_32_gpu/gmt-test03-20261126-weights-init/dlc_scripts/launch_a3u_sonic_v1.sh
```

默认读取脚本所在代码的 `config/a3u/training.yaml`。换配置用 `GMT_TRAINING_CONFIG`；
残留的 `GMT_AUTO_RESUME_RUN`、`GMT_DATA_CONFIG`、`GMT_MOTION_INDEX`、`GMT_SAMPLING_CONFIG` 必须移除。
详细资源、日志、完整保存和故障恢复说明见 [DLC 训练](sonic_v1_dlc.md)。

## 3. 各任务从头训练

下面未使用实验 YAML 的其他任务模板不带 `--resume`，表示随机从头训练。A3U 的 YAML 示例则由 `init_checkpoint` / `resume_run` 决定，不能只看命令中是否出现 `--resume`。
环境数是示例起点，不是每种任务、每张卡都已验证的最佳配置；显存不足时先减小 `--num_envs`。
A3U Sonic 的 580 命令沿用已验证的 8 卡 × 8192 环境规模。
全部 5 个 SuperMimic 任务当前仅支持单进程，不要加 `--distributed` 或用 8 进程 `torchrun` 启动。
这些任务默认使用 GPU replay、Inductor 编译和 BF16，首次编译时间不代表稳定迭代速度；只减小环境数不会自动减小全部学习 batch。

本节的 A3U 数据路径使用现有 `data/`；地形任务先使用已存在的 `data/lafan1/walk1_subject1.npz`。
G1/SMPL 的动作必须匹配相应机器人及关节、刚体布局，不能直接把 A3U 的整个 `data/` 目录交给它们。

### 3.1. A3U 平地 Sonic/PPO

v1 任务为 `Tracking-Flat-A3U-Sonic-v1`，默认实验目录 `a3u_flat_sonic_v1`。
按第 2 节使用统一 YAML；要随机从头训练，把其中 `init_checkpoint` 和 `resume_run` 设为 `null`。
单机 8 卡同样可传这一配置：

```bash
OMP_NUM_THREADS=1 python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/train.py --config config/a3u/training.yaml --distributed --viz none
```

v0 任务为 `Tracking-Flat-A3U-Sonic-v0`，实验目录 `a3u_flat_sonic`，每卡全量驻留数据。
使用同一 YAML 时修改 `task`，并在 `data.datasets` 选择能装入单卡显存的训练范围；
`pool` 字段仅对 v1 生效。不要把当前全库规模直接当作 v0 已验证的显存容量。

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

### A3U 实验 YAML：累计总目标

使用 `--config` 时，将 `init_checkpoint` 设为 `null`，填写实际 `resume_run`，
`checkpoint: latest` 或指定 `model_N`，`max_iterations` 填最终累计目标。
例如希望从已完成的第 79000 轮继续到 100000，总目标仍填 100000。
恢复使用 checkpoint 内的迭代信息，不只看文件名。v1 model_79000 的下一次更新为 79001。

续训复用原 run，不能指定比该目录已有完整最新保存点更旧的 checkpoint。
学习状态兼容检查保留；修改数据或权重不阻止恢复模型，但不兼容的采样状态会重建。
若想换一个新实验从旧模型出发，使用 `init_checkpoint`，不使用 `resume_run`。

### 其他未使用实验 YAML 的 PPO CLI

G1、Humanoid 等传统 CLI 模板仍可追加 `--resume --load_run 旧运行目录名 --checkpoint model_N.pt`。
这些不带 `--config` 的普通 PPO 命令仍把 `--max_iterations` 解释为本次追加更新数，并创建新的日志目录；
不要把这个历史语义套用到上面的统一实验 YAML。恢复来源在对应任务实验目录下，
本地续训需要本地可访问的 checkpoint，不会自动访问服务器 CPFS。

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
A3U Sonic、G1、Humanoid 的训练入口不支持 `--check`；A3U 实验 YAML 可用 `--print-config` 检查解析，
其他 CLI 可用 `--help` 查看选项，需要验证仿真时另做小规模短测。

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
