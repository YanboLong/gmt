# 原地精简 NPZ，保留 GMT 与 SuperMimic 训练字段

工具：`tools/prune_npz_training_fields.py`，仅需 Python 3.10+ 标准库，不加载 CUDA、
Isaac Lab 或 NumPy。默认是只读预览；执行需要同时给出 `--apply --training-stopped`。

保留以下 **14 个字段（如果原文件中存在）**，其余 NPZ 成员均移除；不新增原本
不存在的字段。原来的七个大字段也在删除范围内。

- 必需数据：`fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、
  `body_lin_vel_w`、`body_ang_vel_w`。
- 名称与四元数顺序：`joint_names`、`body_names`、`quat_order`、`quaternion_order`。
- **SuperMimic 速度参考点识别**：`body_velocity_reference`、`retarget_version`、`target_robot`。

字段依据为 `utils/motion_data.py::load_motion_arrays`、
`tasks/tracking/mdp/commands.py::MotionLoader` 与
`supermimic/mdp/reference.py::motion_velocity_modes`。SuperMimic 继承 GMT 的动作加载器；
显式的 `body_velocity_reference` 优先，旧文件会根据 `retarget_version=2` 和
`target_robot=a3_ultra*` 推断 link 速度，否则使用 COM 速度。必须保留这三个字段，
以免数组不变却改变训练解释。回归测试直接调用上述实际读取函数验证转换前后等价。

依据 2026-11-24 对 327,616 个 NPZ 的统计，预计由 **182.43 GiB → 95.66 GiB**，
节省 **86.78 GiB（47.57%）**。全库平均每文件 **583.90 KiB → 306.16 KiB**，
这不是每个文件的固定大小；时长、字段和压缩率不同，实际差异见逐文件报告。

## 580 上使用

预览（不创建进度目录、不修改 NPZ 或索引；会遍历全量文件）：

```bash
python3 /mnt/workspace/yanbo/src/gmt/tools/prune_npz_training_fields.py
```

需要每个文件的转换前后大小时，可只读扫描数据并生成 CSV（唯一写入为指定报告）：

```bash
python3 /mnt/workspace/yanbo/src/gmt/tools/prune_npz_training_fields.py \
  --report-csv /mnt/workspace/yanbo/src/gmt/reports/npz_prune_preview.csv
```

CSV 包含相对路径、版本、帧数、fps、`before_bytes`、`after_bytes`、`saved_bytes`、
`saved_percent`、`mode`。预览的 `mode=estimated` 是根据实际 ZIP 条目大小计算的结果，
没有改写 NPZ；正式执行的报告为 `mode=verified`，使用替换后的实际文件大小。
输出 JSON 同时提供全库及每版本的总大小和单文件平均大小。

停止所有读取这批 NPZ 的训练任务后执行，建议放在 tmux 中：

```bash
python3 /mnt/workspace/yanbo/src/gmt/tools/prune_npz_training_fields.py \
  --apply --training-stopped
```

默认数据根目录是 `/mnt/workspace/yanbo/src/gmt/data`，处理四版本目录
`v1-1105`、`v2-1105`、`v3-1724`、`v4-1117`。索引中的路径集合必须与目录内全部 NPZ
一致；不接受未索引文件、缺文件、无来源解释的文件大小变化或叶子 NPZ 符号链接。
默认更新该目录下存在的以下索引：

- `a3u_all_v1v4_equal.json`
- `a3u_all.json`

有其他训练消费者的索引时，必须通过重复 `--index` 一并指定。显式 `--index` 会
替代默认列表，不会自动追加。脚本更新所有指定索引的 `size_bytes`，保持 `schema`、
`root`、数据集权重、动作顺序、路径、dataset 编号、frames 和 fps 不变。

**类别清单不属于训练索引，本工具不修改它。** 当前默认配置的 `category_weights`
为 null，因此不读取分类清单。如果之后启用类别权重，需要刷新 JSONL 清单的
`size_bytes` 及相关校验元信息；分类结果本身不因删除这些字段而改变。

## 参数

以下参数用于 GMT 索引模式；本地 S0 发布目录模式见文末。

- `--data-root PATH`：包含四版本数据的根目录。
- `--index PATH`：待同步索引，可重复；覆盖默认两个文件列表。
- `--state-dir PATH`：持久化进度及索引备份目录；默认 `DATA_ROOT/.prune-training-fields`。
- `--report-csv PATH`：逐文件大小报告。预览时不指定则不写报告；正式执行默认输出
  `STATE_DIR/file_sizes.csv`。显式路径必须以 `.csv` 结尾。
- `--apply`：实际转换；未指定时只预览。
- `--training-stopped`：确认所有读取这些 NPZ 的任务已停止。工具不会调用 DLC API 停任务。
- `--min-free-gib N`：除一个临时 NPZ 外额外保留的空闲空间，默认 1 GiB。
- `--progress-every N`：每处理 N 个文件打印进度，默认 1000。

只允许一个转换进程持有数据根目录的 `.prune-seven-fields.lock`（沿用旧名字，与旧版
七字段脚本互斥），不支持并行启动
多个脚本实例。单进程逐文件处理，内存不容纳整条轨迹，临时 NPZ 最多一个。
索引加载、原始索引备份和元信息更新仍需要额外内存与磁盘空间。

## 安全写入与恢复

每个 NPZ 的保留 ZIP 本地条目原样复制，不解码数组、不重新压缩、不改变精度。
生成新 ZIP 中央目录后，对保留字段进行成员信息及解压 CRC 校验；14 个保留字段的
压缩内容和 ZIP 注释保持原样。其他未知字段及非 NPY 附加条目也会移除。
临时文件与原文件同目录，校验成功、
进度意图落盘后才用原子 rename 替换，并同步目录。

首次转换前备份所有指定索引。默认目录中包含：

- `manifest.json`：本次根目录、索引集合、保留字段、策略版本及备份对应关系。
- `index-N.original.json`：原始索引备份，不会在重跑时覆盖。
- `progress.sqlite`：逐文件旧大小、新大小、转换后 SHA256 与完成状态。
- `status.json`：`incomplete` 或 `complete`，及最终汇总。
- `file_sizes.csv`：每个文件转换前后的实际大小（通过 `--report-csv` 可另设路径）。

磁盘满、校验失败或普通写入错误时终止；未替换的原 NPZ 不受影响，已经完成的
转换不会回滚。此时索引可能尚未全部更新，必须保持训练停止。修复问题后执行
**完全相同的命令，保留原 state-dir**，即可跳过已完成文件、识别 rename 后未记账
的文件，并继续发布索引。不要单独把旧索引备份覆盖回精简后的数据。

只有命令退出码为 0 且本次最终输出 `state=complete`，才表示全部数据和指定索引
已同步完成。成功后重复执行不会再次修改 NPZ。重新启动训练时加载新的索引；已有
索引会附带 `training_identity`：在验证保留的 NPZ 字段内容未变，且动作路径、顺序、帧数、帧率和分组权重完全相同后，继续使用裁剪前的采样身份。实际 `size_bytes` 仍更新为新文件大小，避免单纯删除非训练字段导致续训清空采样历史。若训练元信息或权重发生变化，不能沿用此身份。

不保留完整 NPZ 备份，避免占用另一份全量数据；删除字段无法从进度日志还原。
强制 kill -9/断电可能留下 `.<文件名>.prune-*` 临时文件，重跑不依赖这些临时文件，
但不会自动删除它们；确认转换进程退出后可单独检查这些残留。不要删除进度目录。
不支持 ZIP64 中央目录、4 GiB 及以上单文件或多卷 ZIP，发现这些情况会在预检阶段拒绝。

此版本使用新的 `.prune-training-fields` 进度目录，不能混用旧七字段脚本的进度。
如果旧版 `.prune-seven-fields/status.json` 为 `incomplete`，新脚本拒绝开始，需先使用
旧版完成恢复；旧版已成功完成则可继续运行新版，进一步删除剩余非训练字段。

## 回归测试

```bash
python -m pytest -q tests/test_npz_field_pruning.py
```

测试使用临时合成数据，覆盖压缩/未压缩 ZIP、字节保持、SuperMimic 显式/旧版速度模式、
GMT 名称重排与四元数顺序、逐文件大小报告、CRC 损坏、空间不足、重复执行、
rename 后中断及第二份索引发布失败后的恢复，不访问正式数据。

## 本地 S0 发布目录模式

`--local-s0` 用于 `v50908_npz` 下的 Chingmu、Chingmu_mirror、AMASS 发布目录，
额外依赖 NumPy。它不使用或更新 GMT 索引，不接受 `--index`、`--state-dir`、
`--report-csv`；与远端四版本索引模式分别执行。

```bash
# 先只读预览。
python tools/prune_npz_training_fields.py \
  --data-root /home/yanbo/work/data/s0_share_data/v50908_npz --local-s0

# 停止这些目录的读取/写入任务后原地精简。
python tools/prune_npz_training_fields.py \
  --data-root /home/yanbo/work/data/s0_share_data/v50908_npz --local-s0 \
  --s0-source-root /home/yanbo/work/data/s0_share_data/v50908 \
  --apply --training-stopped
```

只处理 Chingmu/Chingmu_mirror 的发布 `类别/g1/*.npz` 和 AMASS 的
`normal/a3/*.npz`；跳过待审、失败、异常、隐藏/临时和符号链接文件。
Chingmu、AMASS 必须同时符合发布白名单，且未命中 review/failed 报告中的动作名。
Chingmu_mirror 缺少报告时依赖文件内 QC 标记。文件内还必须明确
`review_required=false`、`quality_status=passed_kinematic_checks`，且保留字段符合
预期的 13 字段格式（包含 `quaternion_order`，没有 `quat_order`）。不满足条件的文件保留原样。

保留字段依然按原压缩字节复制，替换前验证来源未发生变化；已精简文件可跳过，
重跑可继续。该模式没有逐文件 SQLite 日志，也不备份删除的诊断字段。
`--s0-source-root` 只在正式执行时写入各数据集的 `SOURCE_ROOT.txt` 来源指针，
不修改所指向的原始数据。
