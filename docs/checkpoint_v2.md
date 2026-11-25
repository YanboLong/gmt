# 自包含压缩 checkpoint（v2）

每一轮由根目录 `model_N.pt`、本轮采样目录和隐藏的
`.model_N.pt.complete.json` 共同组成。它不依赖其他轮数。
根模型的权重、优化器、归一化器、迭代数不因离线转换而修改。

```text
model_79000.pt
.model_79000.pt.complete.json
motion_pool_state/model_79000.pt/
    native_base.pt.gz      # native 策略专用；coverage 策略没有此文件
    rank_00000.pt.gz
    ...
    rank_00031.pt.gz
```

native 全库 visits/failures 以 rank0 保存瞬间的原始 float32 数组为公共
基线；各 rank 保存与基线位模式不同的索引和原值，其他字段全部保存。
gzip 使用级别 1。恢复不求平均、不做浮点减法差值、不量化、不丢弃历史。
CRC、文件 SHA256、解码状态 SHA256 共同检查文件完整性。

## 离线转换

工具只依赖 CPU PyTorch，不会启动仿真或 CUDA。只处理显式给出的训练
目录根层 `model_*.pt`，或显式指定的单个模型，不递归其他实验目录。
源实验必须停止写入。每个 worker 处理一轮，每个进程限制 PyTorch 为
单线程，避免许多进程各自占满服务器的 CPU 线程。

```bash
# 默认仅清点，不修改 checkpoint。
python tools/convert_sampling_checkpoints.py /path/to/run

# 多进程转换并保留旧 rank 文件，便于额外核验。
python tools/convert_sampling_checkpoints.py /path/to/run1 /path/to/run2 \
  --workers 32 --apply --training-stopped --report /path/to/conversion.jsonl

# 验证通过后清理旧 rank 文件；也可在首次转换时直接使用此参数。
python tools/convert_sampling_checkpoints.py /path/to/run1 /path/to/run2 \
  --workers 32 --apply --training-stopped --delete-originals \
  --report /path/to/cleanup.jsonl

# 完成后独立审计新文件的全部 rank 状态与转换时的原始摘要。
python tools/convert_sampling_checkpoints.py /path/to/run1 /path/to/run2 \
  --workers 32 --verify-only --report /path/to/audit.jsonl
```

`--workers` 指同时处理的 checkpoint 数，不是训练 GPU 数。可重复运行：
已完成的轮数会验证新格式；若上次在删除旧文件期间中断，只清理仍存在且
与原始 SHA256 一致的旧文件。退出码非零表示至少一轮失败，报告保留原因。
重新运行同一命令可继续处理；不要在转换时启动该目录的续训或另一个写入器。

转换过程：验证旧 v1 清单（若存在）及全部 rank/采样契约 → 临时文件编码
→ 用生产解码器逐字段、逐位比较 → 再检查源文件未变化 → 原子发布新清单
→ 从最终路径再次验证 → 按原文件 SHA256 验证后删除旧 rank 文件。
根模型文件始终保留。新清单中的 `conversion` 保存源指纹与每个 rank 的
原始状态摘要，供删除后审计。隐藏的 `.conversion.lock` 是空的进程锁文件。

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
备份和恢复必须包含根模型、对应采样目录、隐藏完成标记三个部分。
