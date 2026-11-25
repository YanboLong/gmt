# 580 GMT 性能对照：2026-10-31

## 结论

建议在当前 A3U Sonic 配置上选用第 2、3、4 项组合。两次基线合并平均 **5.767 秒/轮**，组合平均 **5.547 秒/轮**，总耗时下降 **3.81%**，吞吐量提高 **3.96%**。
第 1 项 Newton 完整控制步图虽能减少调度，但当前实现会改变关节加速度和接触历史的更新频率，已实测改变奖励，**不作为等价优化启用**。

三个 PPO 开关已实现，默认仍为 `false`。所有代码先在本地修改，再经 `tools/sync_dsw.sh` 同步到 `/opt/yanbo/gmt`。本地 Git HEAD 为 `93cfa11`，候选改动保留在工作区，未自动提交。

## 对照条件

- 580 的 8 张 NVIDIA GeForce RTX 4090，驱动 580.95.05；每卡 8192 环境，总计 65536。
- `Tracking-Flat-A3U-Sonic-v0`，完整 `./data` 动作库，共 5096 个文件。
- 每轮采样 24 步，PPO 5 个 epoch × 4 个 minibatch；每卡每个 minibatch 49152 条样本。
- 每次独立进程从同一个 `model_7000.pt` 恢复，种子 42，运行 50 轮（7000–7049）。统计去掉前 10 轮，仅使用 7010–7049。
- 保留 `GMT_VALIDATE_FINITE=1 OMP_NUM_THREADS=1`、异常采样丢弃、value-loss 守卫、多卡异常同步和标准差限幅。
- `agent.save_interval=100000`，避开窗口内保存 checkpoint；最终仍保存测试权重。日志与 Git 源码快照保持启用。
- 采样及 PPO 分段计时都在边界同步 CUDA；总耗时还包括日志等额外开销。计时来自 rank 0 的 `iteration_timings.csv`。
- 每组顺序独占 8 张卡；原始基线在候选组前后各运行一次。所有测试输出隔离在 `a3u_perf_20261031`，不参与正式 `a3u_flat_sonic` 的自动续训选择。

## 实测速度和显存

![8 卡训练性能对照](performance_20261031/iteration_time.png)

- **原始基线**：总耗时 **5.767 s**（相对基线下降 0.00%）；采样 3.976 s，PPO 更新 1.715 s；rank 0 PyTorch 峰值 14.98 GiB。2 次运行，共 80 个稳态样本。
- **2 输入梯度**：总耗时 **5.625 s**（相对基线下降 2.47%）；采样 3.934 s，PPO 更新 1.619 s；rank 0 PyTorch 峰值 14.30 GiB。1 次运行，共 40 个稳态样本。
- **3 合并检查**：总耗时 **5.706 s**（相对基线下降 1.05%）；采样 3.945 s，PPO 更新 1.689 s；rank 0 PyTorch 峰值 14.98 GiB。1 次运行，共 40 个稳态样本。
- **4 冗余缓存**：总耗时 **5.646 s**（相对基线下降 2.09%）；采样 3.927 s，PPO 更新 1.649 s；rank 0 PyTorch 峰值 12.45 GiB。1 次运行，共 40 个稳态样本。
- **2+3+4 组合**：总耗时 **5.547 s**（相对基线下降 3.81%）；采样 3.929 s，PPO 更新 1.546 s；rank 0 PyTorch 峰值 11.77 GiB。2 次运行，共 80 个稳态样本。
- **1 完整图（不推荐）**：总耗时 **5.596 s**（相对基线下降 2.96%）；采样 3.810 s，PPO 更新 1.708 s；rank 0 PyTorch 峰值 14.98 GiB。1 次运行，共 40 个稳态样本。

PyTorch 峰值来自完整训练进程的 `training_completion.json`，为 rank 0 的统计；它不等于 `nvidia-smi` 的整卡总占用，后者还包含 Warp、CUDA 上下文等。
单独第 3 项收益较小，约 1%；组合收益也只是几个百分点，不能把 PPO 更新阶段的加速百分比当成整个训练的加速百分比。
按本次平均耗时粗略外推，93000 轮可少花约 **5.7 小时**；实际长训还受 checkpoint 保存、负载和环境变化影响。

## 数值一致性与可靠性

1. **完整 GPU PPO 对照**：使用真实 Sonic 网络、原 checkpoint、8192 × 24 的固定合成 rollout 和 20 次小批次更新，显式采用训练入口原有的 TF32 设置。第 2、3、4 项单独及合用，模型全部参数、参数梯度、AdamW 状态、loss、随机数状态和 value-loss 守卫状态，与原路径逐元素完全相同。
2. **CPU 分支覆盖**：普通 PPO、输入梯度惩罚打开、重建和循环一致性损失打开，均通过精确相等检查；当前默认开关关闭的 PPO 与原 HEAD 实现也通过精确相等对照。
3. **8 卡 NCCL 故障注入（小网络验证通信分支）**：在 rank 3 分别注入 NaN、Inf 和异常 loss，原检查及合并检查两种模式都能让全部 rank 一致拒绝更新，并恢复后续正常梯度归约，没有死锁。
4. **17 个相关测试、5 个子测试通过**：包含两种检查模式的双进程采样丢弃恢复、normalizer 恢复、异常定位、辅助损失缓存保留和 Sonic 导出元数据。
5. **固定动作物理对照**：32 环境、80 个控制步、中途显式 reset；包括原始路径重复运行、移除重复观察、Newton 原生路径。移除重复观察保持随机数状态、刚度、阻尼、力矩上限和结束标志一致，物理/奖励差异处于原始重复运行的相近量级。
6. 本次完整训练组的异常计数、丢弃采样计数及短程 reward / MPJPE 指标保存在 [summary.json](performance_20261031/summary.json)。所有已完成组均未触发异常更新或丢弃采样。

第 4 项每卡采样缓存从 **4297.69 MiB** 降到 **2532.19 MiB**，减少 **1765.50 MiB（1.72 GiB）**。纯 PPO GPU 对照（与训练一致的 TF32 设置）峰值从 12188.85 MiB 降到组合的 8957.51 MiB；完整训练峰值见上面的实测结果。

这些结果支持当前配置下的数值等价和短程可靠性；没有完成 93000 轮、多种随机种子的最终收敛对比，不能据此声称长期收敛质量已得到证明。固定动作实验中原始路径重复运行本身也不是逐位确定的，因此完整训练不能要求轨迹逐位一致。

## 为什么暂不启用 Newton 完整图

实际配置已确认 `use_newton_actuators=true`、`use_cuda_graph=true`、`decimation=20`，固定动作实验的 `physics_handles_decimation=true`。
当前 Isaac Lab 实现中，原始路径每个 1 ms 物理子步调用 `scene.update`，完整图路径每个 20 ms 控制步调用一次。A3U 的接触历史长度为 3，奖励使用历史接触力；关节加速度也依赖缓存更新时间。

固定动作对照的关键结果（奖励分项为带权、除以控制 dt 的 `_step_reward`）：

- 关节加速度奖励平均绝对差：原始重复运行 **0.00209**，Newton 完整图 **0.19052**。
- 非期望接触奖励平均绝对差：原始重复运行 **0.001289**，Newton 完整图 **0.021484**。
- 接触力历史平均绝对差：原始重复运行约 **0.05484**，Newton 完整图约 **2.27888**。
- 刚度、阻尼、effort limit 和随机数状态一致；测试的实际力矩均未超限。通过这些项目不代表奖励语义等价。

因此，完整图目前不能作为“只提速”的替换。后续应先让子步加速度、接触历史与相关遥测保持原有语义，再重新进行物理和训练对照。奖励已经改变时，不能直接用更高的训练 reward 判断效果更好。

## 正式训练如何选择

在原有 A3U Sonic 训练命令末尾追加这三个参数，本地和服务器相同：

```bash
agent.algorithm.optimize_input_grad=true \
agent.algorithm.batch_finite_checks=true \
agent.algorithm.prune_unused_buffers=true
```

输入梯度惩罚实际需要输入导数时，第 2 项恢复原求导路径；重建/循环损失启用时，第 4 项保留 clean-command。重复观察消除只针对已核实的标准 motion-command 函数，其他自定义观察函数保持原样。

本次性能认证针对 A3U Sonic，不向其他任务或网络直接外推。完整训练命令见 [train.md](train.md)。

## 记录与复现

服务器原始实验目录：`/mnt/workspace/yanbo/src/gmt/logs/rsl_rl/a3u_perf_20261031`。
源 checkpoint：`/mnt/workspace/yanbo/src/gmt/logs/rsl_rl/a3u_flat_sonic/2026-10-31_02-23-52_a3u_gmt_8gpu/model_7000.pt`。

本目录保存各组逐轮 CSV、[汇总 JSON](performance_20261031/summary.json)、[GPU 数值对照](performance_20261031/ppo_gpu_parity.json)、[物理对照](performance_20261031/env_comparison.json)、[最终运行指纹](performance_20261031/final_runtime_metadata.json)和 [SVG 图](performance_20261031/iteration_time.svg)。完整物理轨迹使用服务器的 `env_*_v3.npz`；早期记录脚本调试输出不作为结论依据。

复现工具：

- `scripts/benchmark_ppo_optimizations.py`：固定 rollout 精确对照、辅助损失分支、8 卡故障注入。
- `scripts/benchmark_env_equivalence.py`：固定动作、显式 reset、物理状态/传感器/奖励分项记录。
- `scripts/benchmark_training_suite.py`：独立实验目录内顺序运行有界对照。`--suffix` 可保留旧结果再重测；已有结果不会覆盖。
- `scripts/summarize_perf_experiment.py`：汇总已完成训练，默认去掉前 10 轮。

源码修改都保存在本地 GMT，通过同步脚本部署；没有临时修改服务器的 GMT 或共享 Isaac Lab 源码。
