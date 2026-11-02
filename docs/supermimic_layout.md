# SuperMimic 代码分层与任务参数

本次调整只重构组织方式和参数归属，保留所有现有任务名称、训练入口、默认数值、网络结构和 checkpoint 格式版本。

## 目录职责

路径均相对于 `source/whole_body_tracking/whole_body_tracking/`：

```text
supermimic/
  learning/                世界模型、actor、critic、优化器、replay、采样
    config.py              所有五个任务的 agent 配置
  mdp/                     共享可微状态、FK、奖励、终止、参考动作和深度/地形几何
  task_config/mdp.py       奖励、终止、世界误差、起身与域随机化的参数及默认值
  runner.py                采集、训练阶段调度、日志、恢复和保存
  gmt_runner.py            GMT 域随机化与恢复任务的训练生命周期适配
  depth_runner.py          深度任务的训练生命周期适配
  exporter.py              平地 full / encoder / decoder 导出
  depth_exporter.py        深度任务的完整与拆分导出
  protocol.py              任务协议选择、物理参数快照和资产兼容校验
  metrics.py               指标名称与纯 Python 收敛检查
  diagnostics.py           控制台排版与动作统计
  scene_terrain.py         IsaacLab 场景网格的射线采样适配
  ...                      运行协议、日志工具、物理后端适配和旧路径兼容入口
tasks/supermimic/
  __init__.py              原有五个 Gym 任务注册
  *_env_cfg.py             机器人、场景、事件、任务变体和 env.mdp 配置实例
  *_env.py                 IsaacLab 环境生命周期
  *mdp.py                  仿真状态读取、奖励捕获、终止原因记录和随机化适配
robots/a3u_names.py        仿真与离线 FK 共用的纯数据关节/身体名称
```

`learning` 使用共享数学和任务参数，不导入 `tasks`。`mdp` 不导入学习算法或 IsaacLab 环境；参数 schema 同样不依赖 IsaacLab。项目顶层 `whole_body_tracking.__init__` 原有的 Gym 自动注册行为仍然保留，因此直接导入整个扩展仍会注册任务；这不表示共享数学层依赖任务注册。

`supermimic/algorithm.py`、`state.py`、`gmt_state.py` 等原路径是兼容入口，指向新目录里的同一个模块对象。旧 import、类的 pickle 路径和已有 Gym agent entry point 继续有效。新功能应添加在新目录，不在兼容文件中复制实现。

2026-11-01 文件精简将两个相关源码目录从 92 个 Python 文件减少到 85 个，保留 26 个旧路径兼容文件。合并关系：

- `learning/depth_config.py`、`learning/gmt_config.py` → `learning/config.py`。
- `task_config/recovery.py`、`task_config/randomization.py` → `task_config/mdp.py`。
- `gmt_contract.py`、`asset_compat.py` → `protocol.py`。
- `convergence.py` → `metrics.py`。

被合并模块的旧 import 路径由各包 `__init__.py` 中的显式别名保留；agent 和 recovery 配置类保留原有 pickle 身份。没有自定义导入查找器。别名初始化只加载标准库代码，共享 MDP 导入不会提前加载学习算法或仿真运行时。独立实验监督脚本直接读取 `metrics.py`，仍不启动 Torch/CUDA。

平地与深度导出继续保留各自的网络包装和输入协议，在 `exporter.py` 共享物理状态恢复、ONNX 验证、manifest 字段、暂存发布及旧导出清理。所有图验证通过后才替换已有导出文件。完整图、encoder、decoder 和深度 encoder 的名称与接口不变。

`TerrainMap.from_scene` 保留为旧接口，调用时才转交给场景适配层；新的环境适配代码直接调用 `scene_terrain.rasterize_scene`。FK 读取模型文件时需要 USD 或 MuJoCo 的模型读取库，但不会再为获取名称而导入 IsaacLab 机器人或任务配置。

## 参数入口

每个环境配置持有独立的 `mdp: SuperMimicMdpCfg`。真实仿真奖励与想象轨迹使用同一个 `TrackingMath.mdp_cfg` 快照；环境记录的 `root_height` / `root_tilt` 原因也调用同一终止函数。

- `env.mdp.rewards`：八个基础奖励。六个高斯项分别有 `weight` 和 `std`；`action_rate_l2` 与 `joint_limit` 是带负号的权重。
- `env.mdp.sonic`：四个 SONIC 奖励的权重、局部点误差尺度、角速度死区及电机利用率惩罚参数。是否启用仍由原来的 `env.sonic_rewards` 控制。
- `env.mdp.termination`：相对参考的高度阈值、重力投影差阈值，以及想象生存概率的平滑宽度。`root_tilt` 的单位不是角度。
- `env.mdp.recovery`：起身分支的高度/重力奖励权重，以及绝对跌倒判据的平滑宽度。
- `env.mdp.world_error.training_floor`：世界模型误差归一化下限，依次对应根部位置、旋转、线速度、角速度、关节位置、关节速度。
- `env.mdp.world_error.prediction_scales`：世界模型诊断指标的物理尺度，顺序同上；不改变世界模型训练损失。

原有起身任务的 `env.recovery_height_std`、`env.recovery_height_fraction`、`env.recovery_upright_min`、`env.recovery_align_*`、`env.recovery_grace_s` 等继续保留。这些值已经属于任务配置，默认值集中在 `task_config/mdp.py`，以免改变现有命令和 checkpoint 的 recovery 字段。

`agent.world_error_scales` 保留为诊断尺度的旧别名。只修改任意一个入口时按该值生效；两个入口都显式偏离默认值且不一致时立即报错。新命令建议使用 `env.mdp.world_error.prediction_scales`。

训练命令仍是：

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file data/ --logger tensorboard --viz none
```

例如，**新实验**可以通过现有配置覆盖机制修改奖励，而不编辑算法源码：

```bash
python scripts/train.py \
  --task Tracking-Flat-A3U-SuperMimic-gmt-v0 \
  --motion_file data/ --logger tensorboard --viz none \
  env.mdp.rewards.motion_global_root_pos.weight=0.5 \
  env.mdp.rewards.motion_global_root_pos.std=0.3 \
  env.mdp.termination.root_height=0.25
```

上例仍使用原默认值。所有奖励仍只乘一次控制周期 `dt`；基础理论最高每步奖励仍为 `5 × dt`，当前 Flat-GMT 任务启用附加奖励后为 `7 × dt`（`dt=0.02` 时为 `0.14`）。修改权重时，episode 归一化回报和采样器使用的最高每步奖励随实际配置更新。

当前 `Tracking-Flat-A3U-SuperMimic-gmt-v0` 的 VR 项对齐 GMT-Sonic：`torso_Link` 局部坐标系，双腕与双脚踝原点共四个点，零偏移，权重 2.0，尺度 0.1 m。真实仿真与想象轨迹共用同一计算。抗抖仍使用 torso 与双腕；两个电机 TN 项保持原定义。

任务在 `tasks/supermimic/gmt_env_cfg.py` 中选择 `env.mdp.sonic.vr_revision=2` 和权重 2.0。schema 中的 revision 1、权重 3.0 保留为历史 checkpoint 缺少字段时的解释方式，不是当前 Flat-GMT 任务的训练默认值。旧 revision 1 的 pelvis 三点定义仅用于历史配置恢复；未启用附加奖励的其他任务维持原有默认配置。

新 checkpoint 的 `reward_configuration` 记录 revision 2、四点与 torso 锚点。旧权重仍可按保存的奖励定义 play/evaluate/export；严格续训检查会拒绝新旧奖励目标混用。

## 恢复与部署兼容

- 网络层、输入顺序、FSQ、参数键名和 persistent buffers 保持不变；算法版本和 checkpoint 格式版本不递增。
- 新 checkpoint 的 `contract.mdp_configuration` 保存完整任务数学配置，同样写入运行目录的 `supermimic_contract.json` 和导出 manifest。
- 旧 checkpoint 没有这个字段时，按历史固定默认值解释；现有 SONIC 启用状态、起身参数、机器人资产校验仍分别沿用原字段。
- 完整续训会检查奖励、终止阈值和世界模型训练误差下限，避免在不知情时更换训练目标。诊断用的 `prediction_scales` 和原有日志/编译运行选项仍可改变。
- Play/evaluate 在创建环境前恢复保存的数学配置。命令行显式指定的 `env.mdp.*` 覆盖只影响对应字段。
- ONNX 的完整/拆分接口以及后续 RKNN 转换接口保持不变；导出仍只保留最新一套文件。
- 原有完整恢复不保存仿真/replay 内存状态，恢复后重新采集 replay；本次没有改变这一行为。

## 回归检查

```bash
PYTHONPATH=source/whole_body_tracking:tests OMP_NUM_THREADS=2 \
  python -m pytest -q tests/test_supermimic*.py \
  tests/test_rknn_export.py tests/test_checkpoint_rknn_hooks.py
```

`test_supermimic_refactor.py` 覆盖旧/新模块身份、旧 pickle 路径、分层依赖、五任务配置序列化与隔离、配置到奖励/终止/世界误差的传播、旧 checkpoint 默认值与不匹配拒绝、play 配置恢复和可微编译。现有测试继续覆盖优化器恢复、采样、被动足、起身、深度任务和完整/拆分 ONNX。

### 2026-11-01 文件精简验证

- 常规回归 333 项通过、104 个子检查通过；单独运行四变体编译/学习/恢复/导出测试，1 项与 4 个子检查通过。
- 13 项因无 CUDA 或未配置指定版本的可选 vibed 参考仓库跳过；本次验证范围为 CPU，不包含 GPU 物理仿真训练。
- 五个任务的环境与 agent 配置和精简前一致，统一训练入口 `--check` 全部通过。
- 五种数学配置的 154 个奖励、诊断、梯度、终止和世界模型输出张量逐元素完全一致；固定种子的采样结果、概率与保存状态也完全一致。
- 实际 60000、22000 轮 checkpoint 的网络和优化器恢复成功，策略输出与旧代码完全一致。
- 实际平地权重以及深度、被动足、起身测试权重的完整/拆分 ONNX 文件字节与 manifest 内容均与精简前一致。RKNN 导出工具及 checkpoint 导出调用的回归测试通过，未在此验证中重新生成 RKNN 二进制。

本地完整记录：`tmp/supermimic_simplify_validation/summary.json`；日志和导出对照保存在同一目录。
