# DSW 580 私有运行副本

本地 `/home/yanbo/work/code/crc/gmt` 是代码的唯一维护位置。580 从
`/opt/yanbo/gmt` 运行；服务器使用从当前提交开始的浅历史（depth=3），当前 commit、分支及未提交的工作区改动与本地一致。
历史深度统一由 `tools/_dsw_remote.py` 的 `GIT_HISTORY_DEPTH` 设置；同步记录快照实际提交数并据此校验，兼容不足三个提交的仓库及合并历史。
本地完整历史、其他分支和标签始终保留在本机。
不要在服务器修改代码、提交或切换分支，下一次同步会以本地为准覆盖。

## 同步

在本地 GMT 仓库执行：

```bash
bash tools/sync_dsw.sh --dry-run  # 只预览
bash tools/sync_dsw.sh            # 同步并校验，等价于 --apply
bash tools/sync_dsw.sh --verify   # 检查内容、当前提交及工作区状态
```

独立 DLC 代码副本可指定共享目录，默认 `/opt/yanbo/gmt` 的行为不变：

```bash
bash tools/sync_dsw.sh --destination /mnt/workspace/yanbo/src/gmt/test_32_gpu/gmt-test02-20261117-nativepool-v1 --dry-run
bash tools/sync_dsw.sh --destination /mnt/workspace/yanbo/src/gmt/test_32_gpu/gmt-test02-20261117-nativepool-v1 --apply
bash tools/sync_dsw.sh --destination /mnt/workspace/yanbo/src/gmt/test_32_gpu/gmt-test02-20261117-nativepool-v1 --verify
```

每个共享副本使用独立部署锁；仅阻止覆盖正在使用该副本的训练，不影响其他副本。
同步保留深度 3 的短 Git 历史及本地暂存/未暂存状态，验证实际提交数、Git 对象完整性和文件校验和。
`data`、`logs` 仍链接到原共享目录，不复制或删除数据。可选目标限制在 `/opt/yanbo/` 或
`/mnt/workspace/yanbo/src/gmt/test_32_gpu/` 下的独立子目录，不能选择数据/日志目录或父目录。

每次本地改动后需要手动运行同步脚本；同步成功时两端一致，并非实时同步。
同步期间不要编辑代码或执行 Git 写操作。脚本按内容校验代码，再检查 commit、分支、工作区状态和浅仓库完整性。
Git 已跟踪的文件（例如 `reports/`）也会同步，避免服务器快照出现虚假的删除；
`tmp/` 已取消跟踪，本地文件保留，服务器上的过期 `tmp/` 副本会移除。
未跟踪的日志、缓存、虚拟环境等不传输。
数据不由此脚本更新，580 继续使用 CPFS 现有数据。

训练进程持有读锁，同步持有写锁；运行中的 GMT 训练会阻止同步。
先让训练保存 checkpoint 并停止，再同步并续训。断线或校验失败后运行副本会标记为
未就绪，重新成功执行同步才能训练。`--dry-run` 和 `--verify` 不修改服务器。
脚本只支持本地主 checkout 的独立 `.git` 目录，不支持 linked worktree。

## 日志与数据自动适配

同一训练和评估入口按仓库位置解析日志路径，与终端当前目录无关：

- 本地：`<本地 GMT>/logs/rsl_rl/<experiment>/<run>/`。
- 580：`/opt/yanbo/gmt/logs` 链接到
  `/mnt/workspace/yanbo/src/gmt/logs`，权重、TensorBoard、配置和 Git 快照都写入 CPFS。
- 580：`/opt/yanbo/gmt/data` 链接到 `/mnt/workspace/yanbo/src/gmt/data`。

部署标记 `.dsw-runtime.json` 仅存在于服务器，记录部署版本、校验时间、链接与锁路径。
训练前检查 CPFS 挂载和链接，挂载缺失时直接报错，避免权重误写到临时系统盘。
数据参数如 `--motion_file ./data` 仍相对工作目录解析，请从 GMT 根目录启动。

Git 快照继续保存 commit ID、分支、工作区状态和相对 HEAD 的 diff；不会自动附上完整仓库。
未跟踪的新文件只显示名称，若需要长期重现训练，应先在本地提交再同步。
日志中的 diff 仍可能包含修改过的源码，按当前选择保留在共享 CPFS。

## 从原训练恢复

580 上使用现有环境，从私有目录执行：

```bash
cd /opt/yanbo/gmt
GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1 \
/mnt/workspace/yanbo/envs/gmt_newton/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/train.py --task Tracking-Flat-A3U-Sonic-v0 \
  --num_envs 8192 --motion_file ./data --distributed --viz none \
  --logger tensorboard --run_name a3u_gmt_8gpu_private_resume \
  --resume --load_run 2026-10-31_02-23-52_a3u_gmt_8gpu \
  --checkpoint model_7000.pt --max_iterations 93000
```

该 PPO runner 的 `--max_iterations` 是本次追加迭代数；从 7000 加 93000，对应原计划
100000 的迭代范围。恢复模型、优化器及归一化状态，仿真环境重新初始化；不是逐位连续运行。
若后来已有更新 checkpoint，应把 run、checkpoint 和剩余迭代数改为相应值。

`/opt` 是 580 容器系统盘，不属于共享 CPFS。不要将它当作唯一备份；若实例重建后
目录消失，重新执行同步脚本并从 CPFS checkpoint 恢复。本地 Git 历史保留在本机，
脚本不自动提交或推送；服务器只能查看当前提交，更早历史请在本地查看。系统盘初始化后还需要可用的 SSH、Python 3、Git、rsync 和训练环境。

同一实例内的 root/管理员仍能读取 `/opt`。本次继续使用 CPFS 上现有的 Python 环境和
IsaacLab 依赖，避免影响 570；这些依赖并未迁入私有目录。共享旧 GMT 源码删除后，
570 不再能从旧路径运行 GMT，需要单独部署运行副本。
