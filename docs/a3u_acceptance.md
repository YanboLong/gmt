# A3U Sonic 验收记录 — 2026-10-10

## 最终训练结果

`Tracking-Flat-A3U-Sonic-v0` 在 `gmt_next` 中使用 Newton MJWarp，完成 **4096 环境 × 50 次 PPO 迭代**，进程退出码 0。每轮采样 24 步，共 **4,915,200 个环境步**。仅使用 `CGC_Sideways_Posture_00122.npz`，随机种子 42，从零开始训练；启用了 `GMT_VALIDATE_FINITE=1`，未触发观察、动作、奖励、损失或模型参数非有限值错误。

- 全部 50 轮采样加更新平均：**2.564 秒/轮**。
- 排除前 5 轮后：平均 **2.541 秒/轮**，中位数 **2.533 秒**，P95 **2.600 秒**。
- 稳态采样平均 **1.687 秒**，学习更新平均 **0.855 秒**。
- 包括逐轮日志、验证等开销：全部平均 **2.590 秒/轮**；稳态平均 **2.557 秒/轮**，P95 **2.615 秒**。
- 50 轮学习阶段总墙钟时间（含最终保存和导出）：**130.157 秒**。
- 完整进程墙钟时间（含冷启动、训练及关闭）：**203.464 秒**。

采样和学习的边界均同步 CUDA，原始逐轮数据保存在 [iteration_timings.csv](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/iteration_timings.csv)，完整统计见 [timing_summary.json](../logs/a3u_acceptance/timing_summary.json)。

## 编译、硬件与环境

最终复验使用独立的空 Warp 缓存，未删除正常缓存。新编译 **67 个 Warp 模块**，模块代码生成及构建累计 **41.936 秒**；启动阶段总计 **69.931 秒**。编译时间包含于启动和可能的首轮中，不能再次加到总时间上。逐模块明细见 [warp_compile.json](../logs/a3u_acceptance/warp_compile.json)。此前使用已有内核缓存的训练启动耗时为 13.233 秒。

硬件为 RTX 4090（24564 MiB）、驱动 580.178.04、Intel Core Ultra 7 265K。每 5 秒采样的全卡显存峰值为 **11700 MiB（11.43 GiB）**，包含桌面等其他进程；PyTorch 峰值分配 **6.32 GiB**，峰值保留 **6.67 GiB**。Warp/PhysX 等非 PyTorch 分配不计入 PyTorch 指标。

测试期间 Xorg、GNOME、浏览器及 ToDesk 仍在运行，Kit 日志显示 CPU powersave profile。因此结果为本机当前负载下实测，未将 GPU 独占或系统调优作为验收条件。[GPU 原始采样](../logs/a3u_acceptance/gpu_samples.csv) 和 [训练前 GPU 状态](../logs/a3u_acceptance/gpu_before.txt) 已保留。

Isaac Lab 固定到官方提交 `8fbdc3852b3f452f84852b1c4f0035a471d4baa6`，使用 conda 环境内的独立 checkout，原 `IsaacLab3` checkout 未修改。版本、输入和输出 SHA-256 见 [environment_manifest.json](../logs/a3u_acceptance/environment_manifest.json)；完整包记录见 [environment_freeze.txt](../logs/a3u_acceptance/environment_freeze.txt)。

## 资产与数据检查

- 转换结果只有 29 个活动关节，头部和手指共 34 个关节固定于零位。
- USD 关节 drive 为零，实例全部展开，资产无外部依赖；[资产验证日志](../logs/a3u_acceptance/asset_validation.log)。
- 6 项数据测试通过，覆盖独立名称映射、缺失与重复名称、四元数元数据冲突、wxyz 转换、旧版索引行为和非法数组；[测试日志](../logs/a3u_acceptance/unit_tests.log)。
- 跨后端验证发现原生 PhysX 排序与 Newton 不同，最终配置使用显式关节/刚体列表，保持训练观察和动作的索引含义一致。最终 Newton 排序与首次训练记录完全一致。

## Isaac Sim PhysX 播放结果

最终 checkpoint 已在 **Isaac Sim Kit + PhysX** 中完成 **1 个环境、1000 个控制步**，进程退出码 0。关节、全部刚体、跟踪刚体及动作维度与最终 Newton 训练记录完全一致；动作、观察与奖励有限值检查通过。

已录制 **1280×720、1000 帧、20 秒**视频，并抽帧确认机器人可见、材质正常、相机跟随有效。未收敛策略可能跌倒和重置，这不影响运行验收。

- [播放视频](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/videos/play/clip_model_49_0000.mp4)
- [播放画面](../logs/a3u_acceptance/play_preview.png)
- [播放日志](../logs/a3u_acceptance/play_physx.log)
- [机器可读播放结果](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/playback_completion.json)

首次 Kit 图形启动需要约 4 分钟，日志明确处于 RTX shader 编译等待；缓存后的最终播放启动正常。该图形编译不属于无渲染 Newton 训练单轮耗时。

## 复现及产物

转换、训练、冷编译计时和播放命令见 [使用说明](a3u_training.md)。最终运行目录是 `2026-10-10_01-01-34_a3u_4096x50_final`。

- [最终 checkpoint：model_49.pt](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/model_49.pt)
- [训练日志](../logs/a3u_acceptance/train_4096.log)
- [环境配置](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/params/env.yaml) 与 [算法配置](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/params/agent.yaml)
- [训练关节与刚体布局](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/robot_layout.json)
- [导出策略 ONNX](../logs/rsl_rl/A3U_flat_sonic/2026-10-10_01-01-34_a3u_4096x50_final/exported/policy.onnx)

50 轮仅用于运行验收，不代表动作已收敛或实机部署可用。
