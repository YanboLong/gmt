# 自包含压缩 checkpoint（v2）

每一轮是一个普通的 `model_N/` 目录，主模型、采样状态和可见的
`complete.json` 都在其中。复制、备份或删除一轮时，只需处理整个目录；
它不依赖其他轮数。模型权重、优化器、归一化器、迭代数不因整理目录而改变。

```text
run/
  model_79000/
    model_79000.pt         # 模型、优化器、归一化和训练进度
    complete.json          # 成员清单、大小、SHA256；不是隐藏文件
    native_base.pt.gz      # native 策略专用；coverage 策略没有此文件
    rank_00000.pt.gz
    ...
    rank_00031.pt.gz
```

保存时各卡先写到 `pending-model_.../`，共同确认成功并写入 `complete.json`，
再原子重命名整个目录。重启不会选择 `pending-*`。任何卡空间不足时，全体跳过
本次保存；上一轮完整目录不动。导出产物仍在 run 的 `exported/` 中，避免每轮
重复保留导出物。只有主 `.pt` 就能推理/导出；完整恢复各卡采样状态需要整个目录。

native 全库 visits/failures 以 rank0 保存瞬间的原始 float32 数组为公共
基线；各 rank 保存与基线位模式不同的索引和原值，其他字段全部保存。
gzip 使用级别 1。恢复不求平均、不做浮点减法差值、不量化、不丢弃历史。
CRC、文件 SHA256、解码状态 SHA256 共同检查文件完整性。

## 离线转换

工具只依赖 CPU PyTorch，不会启动仿真或 CUDA。只处理显式给出的训练
目录根层的旧 `model_*.pt`、新 `model_N/`，或显式指定的单个模型/目录，不递归其他实验目录。
源实验必须停止写入。每个 worker 处理一轮，每个进程限制 PyTorch 为
单线程，避免许多进程各自占满服务器的 CPU 线程。

```bash
# 默认仅清点，不修改 checkpoint。
python tools/convert_sampling_checkpoints.py /path/to/run

# 转换并整理为 model_N/；默认保留旧布局，便于额外核验。
python tools/convert_sampling_checkpoints.py /path/to/run1 /path/to/run2 \
  --workers 32 --apply --training-stopped --report /path/to/conversion.jsonl

# 验证通过后清理旧布局：旧主模型、隐藏完成标记和采样文件。
python tools/convert_sampling_checkpoints.py /path/to/run1 /path/to/run2 \
  --workers 32 --apply --training-stopped --delete-originals \
  --report /path/to/cleanup.jsonl

# 完成后独立审计新文件的全部 rank 状态与转换时的原始摘要。
python tools/convert_sampling_checkpoints.py /path/to/run1 /path/to/run2 \
  --workers 32 --verify-only --report /path/to/audit.jsonl
```

`--workers` 指同时处理的 checkpoint 数，不是训练 GPU 数。可重复运行：
已转换成压缩 v2 的旧 checkpoint **不重新编码采样状态**，只校验并整理目录。
优先使用同盘硬链接，不重复占用大型模型和采样文件的数据空间。
`--delete-originals` 在新目录校验通过后删除仍存在、且与源 SHA256 一致的旧文件。
不加该参数会保留旧布局（包括原有隐藏标记）。若清理中断，重跑可继续完成清理。
空的 `checkpoint-conversion-locks/` 中每轮锁文件防止重复处理，不属于恢复点，
不需要随 checkpoint 备份。退出码非零表示至少一轮失败，报告保留原因。

旧采样编码转换仍执行逐字段、逐位比较；目录整理不改变任何模型或采样文件内容。
目录里的清单记录 `layout: directory`；压缩编码仍是 v2，没有引入新采样编码版本。
`conversion` 保留原始状态摘要，`layout_migration` 记录整理目录前的源文件指纹。
不要在离线转换时启动该目录的续训或另一个写入器。

缺 rank、损坏、合同不一致的旧 checkpoint 会失败，不会被标记成完整新格式。
工具支持 `ragged-v1` 和 `native-ragged-v1` 两种旧采样状态，包括没有旧
完成标记的早期 checkpoint。旧读取逻辑只在本工具中保留。

## 训练恢复

新版训练保存 v2；普通 resume 和自动 resume 均验证完整新格式。
尚未转换的旧采样 checkpoint 会明确要求先转换；同契约恢复若缺文件、
校验不通过或解码失败会报错，不会静默清空采样统计。
没有动作池的 v0 模型，以及只加载根模型的评估、导出流程继续支持。

本格式优化保留原卡数及采样契约；它不实现跨卡数状态迁移。
仿真现场本来不在 checkpoint 中，续训仍从重置后的环境开始。
现有已转换的平铺 v2 checkpoint 继续可读，无需为了续训再次转换。
新保存的 checkpoint 自动采用目录布局。DLC 的 `GMT_CHECKPOINT=model_79000.pt`
仍能找到 `model_79000/model_79000.pt`；也可写 `GMT_CHECKPOINT=model_79000`。
`GMT_AUTO_RESUME=1` 同时检索旧布局和新目录，选择最新完整且校验通过的恢复点。
离线导出 `--checkpoint /path/to/run/model_79000` 或目录内主模型路径均支持。

### 恢复时保存和检查的指纹

32 卡 native checkpoint 主要涉及五类摘要：

- **文件完整性**：`complete.json.files` 保存主模型、`native_base.pt.gz`、32 个 rank 文件各自的大小和 SHA256，共 34 项。手动和自动续训都会检查，即使数据变了、准备重建采样状态也不能缺少原 checkpoint 的成员。
- **全库身份**：主模型的 `motion_pool.catalogue_hash` 及各 rank 的采样契约保存训练清单摘要，涵盖 schema、选中分组/权重、动作顺序、相对路径、帧数、FPS、文件大小，不包含绝对挂载路径。它不是每个 NPZ 内容的 SHA256。
- **采样权重**：`motion_pool.sampling_hash` 保存版本份额、子目录分组、类别权重的摘要；启用类别权重时还包含分类清单的 SHA256。比较的是有效配置，不是 YAML 文件名或注释。
- **共享基线内容**：`native_base.pt.gz` 内的 `sha256` 检查基线配置和 visits/failures 的内容。每个 rank 的 `base_sha256` 必须指向该基线，防止混用其他轮次的状态。
- **每卡状态内容**：32 个 rank 文件各含一个 `state_sha256`，解码后检查完整状态，包括统计、动作池、调度、随机数状态和 Tensor 的 dtype/shape/原始位模式。gzip CRC 另外检查压缩流。

最后两类只在实际解码并复用采样状态时检查。除摘要外，还检查完成标记格式、成员集合、原卡数、rank 身份，以及模型参数结构/形状；采样契约还直接比较抽池容量、换池与同步间隔、随机种子、片段长度及 GMT 自适应参数。这些配置比较不是额外一套文件指纹。

数据范围、动作相对路径或采样权重变化时，native 续训保留模型、优化器、归一化、学习率和轮数，重新初始化动作池及统计；不会以忽略坏文件的方式继续。当前实现不以 Git 提交或全库 NPZ 内容哈希作为续训门槛，也不会在每次恢复时给所有 NPZ 计算 SHA256。驻留动作仍会检查文件大小、帧数/FPS及数组形状和有限值。

目录改名和扩充数据时应重新生成索引，不能复制旧 `training_identity` 强行匹配历史 checkpoint。`complete.json` 中历史 `conversion`、`layout_migration` 收据记录离线操作的原始摘要，不是启动时必须重新读取的旧索引路径。

## NPZ 非训练字段裁剪后的续训

旧索引指纹包含 `size_bytes`，仅删除非训练字段也会改变它。裁剪工具现在在
确认保留字段和训练元信息不变后，向索引写入 `training_identity`，其中记录
原始指纹及排除物理大小后的内容摘要。读取时重新核验摘要，才允许复用原指纹。
路径、动作顺序、帧数、帧率或分组权重变更均不能复用。此过程不修改 checkpoint
的权重、优化器、归一化或任何采样计数；索引仍记录每个 NPZ 的真实文件大小。

## 与 S0 / NVIDIA SONIC 的区别

NVIDIA SONIC 的普通 `ModelSaveCallback` 由主进程写一个 `.pt`，保存 policy、
value、optimizer、scheduler、训练状态以及 `env_state_dict`。动作库导出的
状态为自适应访问/失败统计，没有保存每卡各自的完整池、随机数和环境现场。
因此一个文件可继续训练，但不表示逐卡采样现场完整恢复。

本地 LHM-Robot/S0 的普通保存沿用这一结构，并增加部分训练契约；
`RetentionRankState` 完整恢复路径则另存各 rank 的环境、command 和 RNG 状态，
并写 `complete.json`。不能把常规单文件保存与这条完整状态路径混为一谈。

GMT 可以在技术上把各卡状态集中后写到一个文件，但会增加主进程收集/序列化的
内存与通信压力。当前按卡写入，再原子发布一个目录，保留原有无损采样恢复保证。

来源：
- [NVIDIA 保存回调](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/gear_sonic/trl/callbacks/model_save_callback.py)
- 本地 `LHM-Robot/S0/gear_sonic/trl/callbacks/model_save_callback.py`
- 本地 `LHM-Robot/S0/gear_sonic/trl/callbacks/retention_state_callback.py`
