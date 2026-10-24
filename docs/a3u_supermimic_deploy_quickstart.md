# 在 a3_deploy 中测试 SuperMimic 权重

以下命令针对本机 `/home/yanbo/work/code/archon/a3_deploy` 中已加入的
`supermimic_v2` 控制器，使用 C++ ONNX Runtime + MuJoCo 仿真。
固定使用 34,000 轮 checkpoint，便于复现此前的评估结果；它不是最终收敛模型。
`model_final.pt` 需要先导出成 ONNX，并配套使用生成的 SuperMimic YAML 和动作 CSV。

启动规则：每次加载所选机器人的全部控制器，并逐一预热，启动不预选策略。
控制器选择和单控制器启动参数均已移除；旧版测试目录需按下文重新生成。
固定按键为 `S` 站立、`2` GMT、`3` SONIC、`4` SuperMimic。
日常启动统一读取 `config/robot.yaml` 与控制器 YAML，已删除 `--robot`、`--source`。
从 PD_STAND 按 `4` 后，SuperMimic 使用切入时实测位姿作为固定参考并开始推理；
收到有效实时参考窗口后自动接管。默认配置不包含走路 CSV 路径。

2026-10-23 已在本机验证：窗口版编译成功；重新导出 34k 权重；32 帧、3 次重置的
Python/C++ 一致性检查通过（最大动作误差约 2.38e-6）；无窗口走路片段完成 5.4 秒，
根部位置 RMSE 0.299922 米，未触发失稳判据。没有在本轮人工观察图形窗口。
证据保存在 `logs/supermimic/manual_guide_34000/`。

移除控制器选择参数后已复测：15/15 C++ 测试、三种构建的终端键位测试、四个策略
的自动状态入口，以及完整注册表启动与模型导入测试通过。34k 走路片段的 2703 行
轨迹中，151 列物理状态/目标值与改版前完全一致；新证据在
`logs/supermimic/no_controller_validation/`。

## 1. 在同一个终端准备路径

```bash
conda activate gmt_next
cd /home/yanbo/work/code/crc/gmt

export GMT_ROOT=/home/yanbo/work/code/crc/gmt
export DEPLOY_ROOT=/home/yanbo/work/code/archon/a3_deploy
export SM_CKPT="$GMT_ROOT/logs/supermimic/A3U/2026-10-23_09-35-57_953167_bones_full_v2_until_34000/model_final.pt"
export SM_MOTION="$GMT_ROOT/data/bones-seed/221118/injured_R_leg_walk_ff_start_225_001o002__A069.npz"
export SM_OUT=$(mktemp -d "$GMT_ROOT/logs/supermimic/manual_34000_XXXXXX")
export OMP_NUM_THREADS=1

test -f "$SM_CKPT"
test -f "$SM_MOTION"
test -x "$DEPLOY_ROOT/build-supermimic/sim"
test -x "$DEPLOY_ROOT/build-supermimic/a3_policy_probe"
```

`SM_OUT` 是本次测试目录。每次新测试重新执行 `mktemp` 那一行，避免覆盖历史结果。
各命令成功退出后再执行下一步。

## 2. 窗口版程序

本机已编译好 `build-supermimic-viewer/sim`，可以直接跳到第 3 步。
需要重编译窗口版时执行下面两条命令，保留训练评估正在使用的 `build-supermimic`：

```bash
cmake -S "$DEPLOY_ROOT" -B "$DEPLOY_ROOT/build-supermimic-viewer" \
  -DCMAKE_BUILD_TYPE=Release \
  -DA3_MUJOCO=ON -DA3_VIEWER=ON \
  -DA3_AGIBOT=OFF -DA3_RKNN=OFF -DA3_ROS2_REFERENCE=OFF \
  -DA3_TESTS=OFF -DA3_TOOLS=OFF

cmake --build "$DEPLOY_ROOT/build-supermimic-viewer" --target sim -j 2
```

## 3. 导出权重、动作和控制器配置

```bash
CUDA_VISIBLE_DEVICES='' python scripts/supermimic/export_deploy.py \
  --checkpoint "$SM_CKPT" \
  --motion_file "$SM_MOTION" \
  --deploy_root "$DEPLOY_ROOT" \
  --output "$SM_OUT/bundle"
```

生成 `bundle/policy.onnx`、`bundle/motion.csv`、`bundle/supermimic.yaml` 和
`bundle/manifest.json`。导出器还会验证 PyTorch 与 ONNX 输出。
使用生成的 YAML 保留关节顺序、PD 参数、动作尺度和历史观测约定。
生成文件包含绝对路径；换存放位置时应重新导出。

## 4. 验证 C++ 输入和输出，再做完整片段评估

```bash
CUDA_VISIBLE_DEVICES='' python scripts/supermimic/validate_deploy.py \
  "$SM_OUT/bundle" --deploy_root "$DEPLOY_ROOT"

CUDA_VISIBLE_DEVICES='' python scripts/supermimic/evaluate_deploy.py \
  --bundle "$SM_OUT/bundle" \
  --deploy_root "$DEPLOY_ROOT" \
  --output "$SM_OUT/reference" \
  --initialization reference

cat "$SM_OUT/bundle/parity.json"
cat "$SM_OUT/reference/evaluation.json"
```

一致性检查应有 `"passed": true`，覆盖 32 帧及 3 次重置。
无窗口评估实际调用 `a3_deploy/build-supermimic/sim`，自动创建独立仿真配置：
自由基座、传感器噪声关闭、硬件后端和外部通信关闭、参考轨迹不做朝向对齐。
该配置副本保留全部控制器，参考来源统一使用本地动作，不覆盖日常部署配置。

结果文件：

- `reference/evaluation.json`：是否完成、首次失败时间、位置/姿态/关节误差、推理耗时。
- `reference/trace.csv`：500 Hz 状态与控制记录；策略运行频率为 50 Hz。
- `reference/simulation.log`：C++ 程序日志。
- `reference/command.json`：实际执行命令。
- `reference/deployment/config/`：完整控制器配置副本，SuperMimic 使用本次导出的权重。
- `reference/simulation.yaml`：本次评估的物理与噪声配置。
- `evaluation.json` 的 `loaded_controllers`：启动实际加载的控制器清单。

对于上述 34k 走路片段，刚验证的结果是 `completed: true`、`first_failure_s: null`、
`fault_rows: 0`、持续 5.4 秒。`completed` 只表示没有触发高度/倾斜/模式失败，
不表示位置跟踪误差为零；根部位置 RMSE 仍约 0.30 米。

## 5. 打开窗口观察同一段动作

在 Archon 的图形桌面终端中执行。使用上一节生成的 `reference/deployment` 完整配置目录，
保持与无窗口评估相同的物理和噪声设置：

```bash
SM_STEPS=$(python -c 'import json,sys; print((json.load(open(sys.argv[1]))["frames"]-1)*10+3)' "$SM_OUT/bundle/manifest.json")

"$DEPLOY_ROOT/build-supermimic-viewer/sim" \
  --root "$SM_OUT/reference/deployment" \
  --backend mujoco \
  --auto supermimic \
  --reference-initialization \
  --realtime \
  --steps "$SM_STEPS" \
  --trace "$SM_OUT/viewer-$(date +%Y%m%d_%H%M%S_%N).csv"
```

本例完整动作长 5.4 秒，播放后自动退出；重新执行启动命令可以再次播放。
`--steps` 按当前 50 Hz 参考、500 Hz 控制计算，另留 3 次启动迭代，与自动评估一致。
实时播放可能受桌面渲染和当前训练负载影响；定量评估使用第 4 步的结果。

`--reference-initialization` 会在策略切入前把关节位置/速度和根部位置/姿态/速度设为
动作第 0 帧。它用于复现既有评估，不代表默认站姿切入已经通过验证。

## 6. 可选：使用本地动作测试从 PD 站立手动切入策略

这是一项明确使用本地 CSV 的切换测试，按 `4` 后立即播放本地动作；它不是等待外部参考的日常启动。
结果不计入参考初始化的 8 动作评估。
加载同一权重但不添加 `--auto`、`--reference-initialization` 或固定步数：

```bash
"$DEPLOY_ROOT/build-supermimic-viewer/sim" \
  --root "$SM_OUT/reference/deployment" \
  --backend mujoco \
  --realtime \
  --trace "$SM_OUT/manual-entry-$(date +%Y%m%d_%H%M%S_%N).csv"
```

完成初始化后，在窗口中按 `S` 进入 PD 站立，姿态稳定后按 `4` 切入已加载的
SuperMimic 跟踪策略。关闭窗口退出。此流程尚未做稳定性验收。
评估脚本中的 `--initialization default` 表示旧的自动启动路径，仍会读取参考的初始关节姿态，
不能代替这里的手动 PD 站立切换测试。

键位固定为 `2` → GMT、`3` → SONIC、`4` → SuperMimic。每次启动均加载 GMT、
WBT、SONIC、SuperMimic，且任一控制器加载或预热失败都会阻止启动。
默认配置的 `supermimic_config_file` 已绑定
`config/a3_ultra/a3_supermimic.yaml`，当前使用 2026-10-24 01:21:04 训练的 33k 权重，默认参考类型为 `ros2`。
预置走路 CSV 只供显式本地播放使用。
上述 `--auto supermimic` 用于仿真自动评估，它通过与按键 `4` 相同的
`supermimic_config_file` 状态绑定进入策略，仍先加载并预热全部控制器。

日常无外部参考检查使用带 ROS 支持的默认程序，不指定本地播放：

```bash
"$DEPLOY_ROOT/build/sim"
```

按 `S` 后按 `4`：立即进入 `TRACK controller=a3_supermimic`，日志显示
`entry fallback active`。此时以切入时的关节角和骨盆姿态填充 11 帧目标，
目标关节速度、根部线速度和角速度为零；实测速度仍保留在本体观测中。
等待期间这份目标快照保持不变，收到有效窗口后显示 `first live reference window active`，自动接管。
默认 `align_heading: true`：首次实时窗口接入时，将参考的初始 yaw 对齐当前实测骨盆 yaw，
之后保持该偏移，保留参考转向与 roll/pitch；断流恢复不重新对齐，退出重入会重新初始化。
对齐复用公共控制器逻辑，终端显示 `[policy] heading aligned at entry: reference_offset_deg=...`。
蓝色虚影使用独立的 `/a3/reference_visualization` 话题，并非策略对齐后的参考窗口。
NPZ 播放器每次循环/切换动作时通过 `/a3/base_pose` 捕获实测 X/Y，重定位参考与虚影起点；
世界坐标系虚影由 sim 直接显示，动作高度保留。位置反馈由新版仿真发布，需重启 sim 和播放器。

旧评估目录中的配置仍是 `motion`；指定这些目录表示要播放其中配置的本地动作。
实时参考直接兼容 GMT/SONIC 使用的 `/a3/joint_action` 消息；新鲜延迟窗口就绪后自动接入。
SuperMimic 从相邻 20 ms 参考位姿差分构造模型需要的根部线速度、角速度，
四元数差使用最短旋转并先得到世界坐标系角速度，再按训练契约转到根部局部坐标系。
消息若提供根部速度扩展字段则优先直接使用，具体格式见 a3_deploy README。
尚无完整窗口时仍保持切入快照；普通断流沿用公共 `hold_last`。

这里的“当前位姿参考”仍由神经网络输出控制动作，不等于固定 PD，也不能据此宣称权重能够站稳。
此前 `reference_guard_validation/` 验证的是已删除的拒绝切入行为，不适用于当前入口。
本次 16 项 C++ 回归、2 项 ROS 构建参考测试、三种构建的 2/3/4 键位检查通过。
34k 离线走路的 2703 行、151 列状态与目标值与原结果完全一致。
无发布端、默认配置、自由基座测试运行 5.17 秒：没有倒地，但水平位移约 1.02 米，
最大倾斜约 0.211 rad、最大关节变化约 0.896 rad，尚未实现静止站稳。
本次验证保存在 `logs/supermimic/measured_reference_validation/`，其中
`no_reference_result.json` 记录实际仿真结果，`entry_test.log` 记录参考输入数值测试。

## 7. 可选：重跑固定 8 个动作

```bash
CUDA_VISIBLE_DEVICES='' python scripts/supermimic/evaluate_deploy_suite.py \
  --checkpoint "$SM_CKPT" \
  --suite "$GMT_ROOT/logs/supermimic/deployment_suite.json" \
  --deploy_root "$DEPLOY_ROOT" \
  --output "$SM_OUT/suite"

cat "$SM_OUT/suite/summary.json"
```

脚本逐个导出并使用 C++ MuJoCo 评估走路、跑步、跳跃、舞蹈、下跪、转向和两项压力动作。
34k 的既有结果为 8/8 完成，但各项位置误差应一并查看。

## 更换权重或动作

修改 `SM_CKPT` 或 `SM_MOTION`，创建新的 `SM_OUT`，从第 3 步重做导出与验证。
参考动作必须是匹配 A3U 关节/身体契约的 50 Hz NPZ。
若要对比历史全库评估回报最高的 14k checkpoint，可使用：

```bash
export SM_CKPT="$GMT_ROOT/logs/supermimic/A3U/2026-10-23_02-39-00_433438_bones_full_v2_until_14000/model_final.pt"
export SM_OUT=$(mktemp -d "$GMT_ROOT/logs/supermimic/manual_14000_XXXXXX")
```

14k 的全库回报更高，但固定 C++ 8 动作评估当时是 6/8 完成；这两个指标衡量不同方面。

## 常见提示

- `Viewer not compiled`：窗口启动应使用 `build-supermimic-viewer/sim`。
- `Trace exists` / `FileExistsError`：创建新输出目录；不要覆盖已保存的评估记录。
- 无法连接显示器：图形窗口需在 Archon 桌面会话执行；SSH 无图形连接时使用第 4 步。
- 测试的权重不符合预期：确认 `--root` 指向本次生成的 `reference/deployment`，
  `--auto supermimic` 用于自动评估，手动切入使用 `4`。
  启动日志应该列出全部四个控制器；加载 GMT/SONIC/WBT 是正常行为。
