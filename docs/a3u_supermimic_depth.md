# A3U 单阶段深度与地形 SuperMimic

> 2026-10-29 更新：当前 A3U 任务已统一为被动足模型，33 个仿真关节、29 个策略动作，1 ms 物理步长 / 20 ms 控制周期。原策略输入和编码协议保留，世界模型扩展至 33 关节。旧 29 关节 checkpoint 可按原协议导出，但不能直接完整续训。地形参考和碰撞也使用新足部几何。详见 [被动足说明](a3u_passive_feet.md)。


任务名：`Tracking-Terrain-A3U-SuperMimic-v0`。使用 GMT 的 `scripts/train.py`、TensorBoard、checkpoint 和导出流程。原来的 `Tracking-Flat-A3U-SuperMimic-v0` 保持独立。

## 相机安装与标定

相机采用 A3U 胯部的 RealSense D415，父刚体是 `torso_Link`，会跟随腰部关节运动。安装参数来自官方 A3U 模型的 `D415_in_torso_joint`：

- 相对躯干位置：`[0.1244809461, 0, -0.0322504623]` m。
- 安装 RPY：`[0, 1.1344640138, 0]` rad，即朝下 65°。
- 名义水平/垂直视场：65° / 40°。
- 仿真深度图：64 × 36；10 Hz 相机、50 Hz 策略。
- 深度使用光轴方向的 Z 值，单位米，默认有效范围 0.45～4 m。

来源：[官方机器人概述](https://open.agibot.com/docs/aimdk/a3-ultra/v3_2/dev_guide/01-a3_overview)、[官方 URDF](https://github.com/AgibotTech/A3-A3U-robot-model/blob/main/a3_ultra_t3d0/urdf/a3u_t3d0_collision_opt.urdf)、[传感器接口](https://open.agibot.com/docs/aimdk/a3-ultra/v3_2/dev_guide/07-06-sensor_data)。对应真实深度话题是 `/hal/waist_front_d415_camera/depth`。

这些是 CAD 安装位置与名义内参；公开资料没有给出某一台相机的出厂 K 矩阵和光心标定偏移。`env.depth_camera_profile` 支持覆盖内参、光心偏移与安装参数。接入真机时应使用该台相机的标定结果。相机配置会在 Hydra 参数解析后重新生成，避免只修改标定配置而没有修改实际射线。

## 同一训练循环

每轮按以下顺序进行，世界模型始终参与在线更新：

1. 相机测得深度，根据安装外参、关节 FK 和 IMU 投影为局部高度与已观测掩码。
2. Actor 接收本体历史、原始行走参考，以及相机地图特征，产生关节动作。
3. 将真实物理 transition、相机地图、地图查询位姿和地形编号写入 replay。
4. 用连续 8 步真实 transition 拟合世界模型；用已观测区域的地形标签训练深度修正网络。
5. 在世界模型内展开 32 步，通过可微回报更新 Actor，再更新 Critic。

`world_only_iterations=0`。初始化的 64 个环境步用于填充 replay，不是预训练世界模型的独立阶段，也没有冻结后再训练策略的步骤。深度修正网络使用监督损失，Actor 的地形编码器使用策略梯度；两者都在本次训练中在线更新。

Actor 不读取模拟器地形真值。世界模型与 Critic 可以读取真值高度图，深度网络只在相机确实观测到的格子上接受监督。未知区域保留 mask，不填入真实地形。相机图像投影是确定性几何计算，卷积网络只学习有界的高度修正。

地图以拍摄时的 root heading 为坐标系，大小为 15 × 21，分辨率 0.1 m。相机更新之间，使用脚部 FK 与 IMU 的短时里程计查询地图；模拟器真实 root 位移只用于误差统计。想象 rollout 从该估计位姿开始，根据世界模型预测的位移重新查询同一张地图，不会凭空获取未来相机图像。

## 地形与参考

场景同时包含平地、随机低台阶、连续上/下楼梯和倒金字塔台阶。每块地形 12 × 12 m，中心有 2 m 平台，台阶宽 0.5 m，课程台阶高度范围 2～8 cm。物理碰撞使用带竖直立面的三角网格，世界模型高度图从同一碰撞网格射线采样。

重置时，将原始行走片段的当前帧平移、朝向对齐到本块地形。Actor 的动作风格指令仍来自原始参考；奖励、Critic 和重置使用随地形抬升的 root 与双脚目标，通过双腿 IK 调整，重新计算相关速度。平地参考保持原值。该几何适配不是动态可行性的证明，日志会显示 IK 残差和足部净空。

正常完成且至少移动 0.8 m、持续 25 步的 episode 可以升级地形；失败会降级。触及地形边界单独记为 `out_of_terrain` 截断，不算 `fallen`。初期建议使用行走片段；将任意跪姿、跳跃、地面动作直接混入此任务不等同于完成相应地形适配。

## 启动

在已经安装 GMT 依赖的环境中，从仓库根目录运行：

```bash
python scripts/train.py \
  --task Tracking-Terrain-A3U-SuperMimic-v0 \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 256 \
  --max_iterations 320000 \
  --logger tensorboard \
  --viz none
```

这是新任务的起始配置，256 个环境不是经过吞吐量搜索得到的最优值。应根据可用显存增加环境与 batch；不要在另一训练已经占满 GPU 时直接启动长期训练。可先加 `--check` 检查配置，不启动仿真。

如需继承已有平地模型，追加 `agent.flat_checkpoint=/absolute/path/model_XXXXX.pt`。它只初始化兼容的世界模型、Actor 和 Critic 权重，新增加的输入分支继续在线学习，不需要另一次教师训练；原 checkpoint 的网络宽度和当前配置必须吻合。继续同一个深度任务则使用 GMT 原有 `--resume --load_run ... --checkpoint ...`。

四个 SuperMimic 任务默认使用 GPU replay、`agent.compile_kernels=true` 和 `agent.amp_dtype=bf16`，启动命令无需重复指定。可用 `agent.compile_kernels=false agent.amp_dtype=none` 显式关闭编译和 BF16；几何计算及 CPU 执行保持 FP32，PPO 配置不变。首次编译时间应与后续迭代时间分开评估。

日志目录：`logs/rsl_rl/a3u_depth_supermimic/<timestamp>_<run_name>/`。保留现有 episode 回报、终止原因、跟踪误差、motion 排名和 `motion_stats.csv`，增加 `Perception/*`、`Terrain/*` 和想象中的可见地图比例。

使用标准 play 入口进行有限步评估：

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Terrain-A3U-SuperMimic-v0 \
  --checkpoint /absolute/path/model_1000.pt \
  --motion_file data/lafan1/walk1_subject1.npz \
  --num_envs 4 --eval_steps 500 --viz none
```

它只加载 Actor 与深度网络，从 checkpoint 恢复相机与参考适配参数，并生成 `playback_completion.json`，包含 episode 统计、实际相机外参与躯干 FK 的误差、地形碰撞与高度地图信息。这个有限时长评估不等同于完整地形通过率评估；原来的 flat 全动作基准脚本不会把新任务误报成平地任务。

## 导出与部署边界

每次保存 PT，同步刷新以下固定文件名，保留最新的完整/拆分 ONNX 与 RKNN：

```text
exported/policy.onnx                         policy.rknn
exported/supermimic_encoder.onnx             supermimic_encoder.rknn
exported/supermimic_depth_encoder.onnx       supermimic_depth_encoder.rknn
exported/supermimic_decoder.onnx             supermimic_decoder.rknn
```

完整模型输入为 `proprio_flat`、`cmd_flat`、`projected_map` 和 `query_pose`。拆分模型分别计算 motion token、terrain token，再与本体历史一起输入 decoder。图像标定、米制 Z 转换、投影、IMU/FK 短时里程计属于模型外的确定性预处理；ONNX 并不直接接收原始相机图像。

低覆盖率边缘的距离特征使用连续置信度衰减，避免 FP16 将很小的覆盖率舍入为零后造成米级跳变；训练和导出使用相同公式，契约记录最小归一化覆盖率 0.0625。导出器会验证完整和拆分推理数值一致性；RKNN 转换失败会保留上一套成功工件，并在日志中报告失败。

该模型需要新的深度输入，不能直接替换现有平地 SuperMimic 的 a3_deploy 权重。当前工作提供 GMT 内训练、评估及可移植推理图；真实 D415/机器人执行端还需按 manifest 接入这些输入。

## 当前验证范围

CPU 测试覆盖相机外参、投影、低帧率查询、地形采样、参考 IK、完整联合学习梯度、checkpoint，以及原平地任务回归。导出测试覆盖 ONNX 与 RKNN PC simulator 的完整和拆分通路；PC simulator 通过不等同于 RK3588 实机验证。

2026-10-25 在本机 RTX 4090 上完成真实 Newton GPU 验证，期间保留原有 4096 环境训练进程：

- 小网络 8 环境连续 40 轮最终回归通过；此前完成 128 轮 checkpoint 恢复训练，四个网络梯度与日志均有限。
- 默认网络宽度、4 环境、小 batch、bf16 的 2 轮训练及完整/拆分导出通过。
- 最终 checkpoint 恢复后，`torch.compile` 的 Inductor 后端与 bf16 联合运行通过；小网络首次迭代含编译约 298.42 s，第二轮 0.94 s。对应记录位于 `2026-10-25_15-22-02_depth_compile_resume/`，这些时间不是正式规模的吞吐量指标。
- 最终小网络权重使用标准 play 在四类地形执行 64 步；相机位置误差最大 `1.91e-6 m`，朝向误差最大 `2.53e-7 rad`，环境原点与地形原点误差为零。
- 训练的每个保存点均实际完成四组 ONNX 与 RKNN 转换及数值校验。

最终小网络回归日志位于 `logs/rsl_rl/a3u_depth_supermimic/2026-10-25_15-17-09_depth_final_validation/`，默认宽度验证位于 `2026-10-25_15-19-39_depth_default_networks/`。这些是代码验证权重，不能用作已学会楼梯通行的策略；短训练中仍然发生跌倒。测试时 GPU 被另一训练共享，迭代时间也不能作为独占 GPU 吞吐量基准。

相机目前通过静态地形射线获得深度，没有模拟机器人自身遮挡与双目匹配的全部失效模式。短时脚部里程计在打滑、腾空时可能漂移；当前仅保留最近一帧地图，没有长期建图。短训练验证的是代码与训练闭环，完整楼梯通过率需要单独的收敛训练和多地形评估。
