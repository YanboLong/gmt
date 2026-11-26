# A3U 训练数据：只维护 data.yaml

`config/a3u/data.yaml` 同时定义公共索引、训练范围和采样权重。v0/v1 共用这一入口：v0 将选中的全部动作加载到每张卡，v1 从选中清单中抽池。训练统一使用本文件，不再维护 `motion_sets` 和 `sampling` 两套 YAML。

## 使用方式

```bash
# DLC：默认读取代码目录下的 config/a3u/data.yaml。
bash dlc_scripts/launch_a3u_sonic_v1.sh

# 选择另一份实验配置，索引文件仍可以共用。
GMT_DATA_CONFIG=/绝对路径/my_data.yaml bash dlc_scripts/launch_a3u_sonic_v1.sh

# 直接训练：v0/v1 都把同一个 YAML 作为 motion_file。
python scripts/train.py --task Tracking-Flat-A3U-Sonic-v1 \
  --motion_file config/a3u/data.yaml --viz none
```

默认 YAML 使用 v1～v5 各 19%、v6 占 5%，目录、类别层关闭。配置在启动时读取；编辑文件不会热更新正在运行的训练。DLC 只接受 `GMT_DATA_CONFIG` 作为数据配置入口；残留的 `GMT_MOTION_INDEX` / `GMT_SAMPLING_CONFIG` 会报错并提示移除。无需另传 `env.commands.motion.sampling_config`。

## 一个 YAML 中的字段

```yaml
index: /mnt/workspace/yanbo/src/gmt/data/a3u_all.json
# 可选 root：覆盖索引记录的数据根目录。
datasets:
  - path: v1-1105
    weight: 19
  - path: v2-1105
    weight: 19
  - path: v3-1724
    weight: 19
  - path: v4-1117
    weight: 19
  - path: v5-1125
    weight: 19
  - path: v6-1126
    weight: 5
directory_weights:
  v1-1105:
    bones-seed: 3
    __other__: 1
category_weights: null
```

- `index`：公共 JSON 元数据清单。只在增加/删除/修改数据时更新；改训练范围或权重不修改它。
- `root`：可选的数据根目录覆盖。`index`、`root`、`category_manifest` 的相对路径均相对于 YAML 所在目录。没有 `root` 时沿用索引中的根目录。
- `datasets`：本次训练选择哪些目录。`path` 相对于数据根目录，可精确到 `v1-1105/bones-seed/230118`。**未列出的数据排除**，所以只训练 v1/v2 时删除其他版本项即可，共用原全库索引，不扫描 NPZ、不生成子集索引。新目录需要先进入公共索引。
- `weight`：所列各项之间的相对份额。全部写正数，或全部省略（按选中组帧数分配基础份额）；不继承公共索引内历史实验权重。混写、零/负数、重复路径和不存在于索引的目录会报错。
- `directory_weights`：可选，在某一项的预算内部继续划分子目录。例中 v1 占全库 19%，bones-seed 在 v1 内占 75%，所以全库目标份额为 14.25%。`__other__` 收纳未列出的目录，省略时默认权重为 1。
- `category_weights`：可选的整动作类别偏好，例如 `{walk: 2, run: 1, jump: 1, __other__: 1}`。启用时需要同 YAML 中的 `category_manifest`。类别由动作各类帧数占比构成；抽中动作后仍可从其他类别的帧起步。`null` 表示不按类别分组，所有类别设为 1 表示等类别分支份额，两者不同。

`datasets` 和 `directory_weights` 中若存在父子路径，动作只归入匹配最深的一组，父组收纳剩余动作。前者在全局各选中组之间分配份额，后者在所属组内部条件归一，二者不要混淆。例如想让 bones-seed **直接占全库 50%**，可将它作为 `datasets` 独立项，给它与其余所有项权重之和相等的权重。

文件中未启用的目录/类别示例均为注释，不影响上述六版本份额。某个动作池缺少分组时，只在当前可用组之间重新归一并记录缺失；目标概率不保证每池条数、实际抽样次数或训练帧时长恰好达到该比例。

## 公共索引与分类

公共索引只生成一次，不需要另一个 YAML 描述建库范围。可以把数据根目录直接交给索引工具（工具拒绝覆盖已有输出；更新时先写新文件，校验后再切换）：

```bash
python dlc_scripts/build_a3u_index.py --code-root "$PWD" \
  --source /mnt/workspace/yanbo/src/gmt/data \
  --data-root /mnt/workspace/yanbo/src/gmt/data \
  --output /mnt/workspace/yanbo/src/gmt/data/a3u_all.new.json --workers 16
```

选择范围只使用索引里的相对路径，不读取 NPZ、不改变原始动作身份。分类清单仍按动作路径、帧数、FPS、文件大小校验；可以包含全库动作，训练只读取选中动作的类别记录。NPZ 精简等操作改变文件大小后，旧分类清单需要更新才可启用类别权重。类别清单可通过 `dlc_scripts/classify_a3u_motions.py` 生成，它是轨迹规则估计，保留 `unknown`，不等同于人工标注。

## 续训

实际选中的动作元数据、分组、权重相同时，沿用采样状态；更换范围或权重后，现有 v1 续训逻辑保留模型、优化器、归一化和轮数，重建动作池及采样统计。文件名或 YAML 所在路径不会单独导致重建。历史四版本等权 YAML 在动作顺序及元数据一致时，可重现旧 `a3u_all_v1v4_equal.json` 的运行时清单，无需再复制一份加权 JSON。当前六版本配置增加了数据并改变份额，会按新配置重建采样状态。

若历史索引已经经过 NPZ 非训练字段精简，离线合并时还需保留旧 checkpoint 身份：`motion_config.register_selection_identity` 会先逐项确认 YAML 选出的清单与旧加权索引完全一致，再将对应的两个摘要保存在公共索引的 `training_identity.selections` 中。它只用于兼容已核验的历史采样状态，不保存权重配置或第二份动作清单；训练仍仅读取公共索引与当前 YAML。修改数据范围、顺序或权重后不会套用旧身份。

原深层、浅层的训练数据 YAML 已移除。只训练 v1/v2 时直接在本文件中保留对应两项即可。`sampling/a3u_foot_geometry.json` 是类别估算工具的足底几何资源，不是另一份训练配置。
