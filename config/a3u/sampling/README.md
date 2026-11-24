# v1 分层采样权重

默认使用 `nativepool_v1.yaml`。版本份额来自动作索引的 `datasets[].weight`；正式四版本索引均为 `1`，所以 v1/v2/v3/v4 各占 25%。目录和类别层默认关闭，版本内部保留原 S0/GMT 评分。启动时用 `env.commands.motion.sampling_config=<配置绝对路径>` 选择其他配置（以启动脚本实际暴露的同名参数为准）。

`nativepool_weighted_example.yaml` 展示可选的目录及类别份额：

- `directory_weights.v1-1105.xsens` 控制 xsens 在 **v1 内部**的条件份额。配置目录的权重彼此相对，`__other__` 收纳该版本剩余目录；未写 `__other__` 时其权重默认为 1。路径相对于版本根目录，最长匹配前缀优先，因此父子目录不重复计算动作。
- `category_weights` 在每个版本/目录桶内分配类别分支份额。分支内部按「S0/GMT 动作评分 × 该动作的类别帧占比」归一，再按类别份额混合。`__other__` 合并未列出的所有类别（包括未显式配置的 `unknown`），默认权重为 1。
- 类别选择的是**整条动作**。选中之后仍由 GMT 决定 bin 和段内随机起点，不限制起点类别，也不保证执行帧时长与类别权重相同。把所有类别权重设为 1 是“各类别分支等权”，不等于关闭类别层；要关闭请写 `category_weights: null`。
- 某轮动作池没有对应来源、目录或类别时，只在当前可用分支间重新归一，并输出缺失分支诊断；不会加入强制入池配额或悄悄丢弃原始数据。权重必须为正数。

类别清单由正式工具 `dlc_scripts/classify_a3u_motions.py` 生成，使用足底高度、根部速度、膝盖和骨盆姿态的互斥轨迹规则。它是运动学估计，保留 `unknown`。工具不修改 NPZ，清单包含每个动作的 `frames_by_class` 及路径、帧数、FPS、文件大小，用于检查分类缓存是否适用。

```bash
python dlc_scripts/classify_a3u_motions.py \
  --index /mnt/workspace/yanbo/src/gmt/data/a3u_all_v1v4_equal.json \
  --output /mnt/workspace/yanbo/src/gmt/data/a3u_v1v4_categories.jsonl \
  --workers 16
```

可添加 `--cache <既有正式清单>` 复用元数据匹配的条目，只计算新动作。旧审计的 `clips.jsonl` 还需同时指定 `--cache-index` 和 `--cache-geometry`，并保留同目录原始 `summary.json` 校验分类规则。工具拒绝覆盖已发布清单；失败结果留在 `.partial` 中，不会发布为成功清单。
