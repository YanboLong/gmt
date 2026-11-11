# A3U Sonic 训练

`Tracking-Flat-A3U-Sonic-v0` 使用独立的 Sonic 网络和 PPO 配置，使用 A3U
机器人与 Newton MJWarp 物理仿真。策略控制 29 个身体关节。转换时将 2 个头部关节和
32 个手指关节固定在零位；原始 URDF 和参考 NPZ 保持不变。此配置是仿真训练基线，
并非用于实机部署的执行器标定。

## 已验证的环境

使用现有的 `gmt_newton` conda 环境、Python 3.12 和可用的 CUDA GPU。
原有的 `IsaacLab3` 检出版本早于 GMT 所需的启动器与关节排序 API。因此，该环境使用
位于 `$CONDA_PREFIX/src/IsaacLab-gmt` 的独立可编辑 Isaac Lab 检出版本，固定在官方提交
`8fbdc3852b3f452f84852b1c4f0035a471d4baa6`。

已验证的物理仿真依赖版本为：Isaac Sim `6.0.0.1`、Newton `1.5.2`、MuJoCo 和
MuJoCo Warp `3.11.0`、Warp `1.16.0`、Newton USD schemas `0.4.1`、USD Exchange
`2.3.0`、PyTorch `2.11.0+cu128` 以及 RSL-RL `5.4.1`。该框架检出版本允许覆盖 Isaac Sim
对旧版 Newton/MuJoCo 软件包的版本锁定，因此 `pip check` 会报告这些元数据冲突。
应通过实际运行 Newton 训练和播放来验证兼容性，不能仅以安装成功作为运行兼容的依据。
完整的已安装软件包快照随验收日志保存。

不要对仓库默认的外部源码路径运行 `uv sync` 来复现此 conda 环境：这些路径指向另一处
本地 Isaac Lab。

## 模型与验证

当前所有 A3U 任务使用仓库自带的被动足模型：
`source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive/usd/a3u_29dof_mjcf/a3u_29dof.usda`，选择 `Physics=mujoco`。
共有 29 个主动关节和 4 个被动足关节；策略仍输出 29 维，原生弹簧不接收策略动作。
物理步长为 1 ms，控制周期 20 ms，使用 Newton MuJoCo-Warp 原生接触。
前掌和脚趾触地属于合法接触。动作参考仍使用原有 29 关节 NPZ，无需修改数据。

```bash
conda activate gmt_newton
python scripts/validate_a3u_asset.py
```

模型已包含在仓库中，无需从旧刚性足 URDF 重新转换。
`convert_urdf_to_usd.py --robot a3u` 仍用于历史 29 关节模型，不会更新当前被动足资产。
主动关节 Kp、Kd 和动作尺度保持原配置；详细机械参数及各任务接口见 [被动足说明](a3u_passive_feet.md)。
旧的完整 SuperMimic checkpoint 无法恢复到 33 关节世界模型；Sonic 策略尺寸不变，但物理模型已改变。

提供的动作数据包含 634 帧，采样频率为 50 Hz。加载器分别依据 `joint_names` 和
`body_names` 映射数组，并识别 `quaternion_order=wxyz`。仿真器内部使用 xyzw 顺序。
同时支持 `quat_order` 和 `quaternion_order` 字段，若两者冲突则报错。没有名称字段的旧版
文件继续使用按索引映射和四元数顺序推断的方式。

## 训练

```bash
GMT_VALIDATE_FINITE=1 python scripts/train.py \
  --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 4096 --max_iterations 50 \
  --logger tensorboard --run_name a3u_4096x50 --viz none

# 20261010
conda activate gmt_newton
export OMNI_KIT_ACCEPT_EULA=YES
cd /home/yanbo/work/code/crc/gmt

GMT_VALIDATE_FINITE=1 python scripts/train.py \
  --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file /home/yanbo/work/code/crc/gmt/data/bones-seed \
  --num_envs 4096 --max_iterations 50 \
  --logger tensorboard --run_name a3u_bones_seed_4096x50 --viz none
```

默认使用 Newton MJWarp，物理仿真步长为 0.001 秒，求解器每步运行一个子步，策略降采样
系数为 20（50 Hz）。每次 PPO 迭代从每个环境采集 24 步，共 98,304 个环境步，随后进行
5 个学习 epoch，每个 epoch 分为 4 个 minibatch。除非明确指定恢复训练，否则从零开始。

A3U Sonic 的 `desired_kl` 为 `0.015`。熵系数前 20,000 轮保持 `0.01`，随后在
10,000 轮内线性降至 `0.003`。若采样时出现非有限动作、观察或奖励，训练会记录异常、
丢弃该轮尚未更新的完整 rollout、重置全部环境，并重试同一 PPO 迭代。连续 5 次失败则停止，
以免在持续异常下无限重试；记录写入运行目录的 `discarded_rollouts.log`。

多卡训练使用 `torchrun`；`--num_envs` 是每张卡的环境数，例如 8 卡 × 8192 共
65,536 个环境。任意 rank 发现非有限采样时，所有 rank 在进入 PPO 更新前统一丢弃
该轮，并恢复观察归一化统计。环境重置与正常采样都在 `torch.inference_mode()` 内执行，
避免修改采样期间生成的 inference tensor 时抛异常。

```bash
GMT_VALIDATE_FINITE=1 python -m torch.distributed.run --standalone --nproc_per_node=8 \
  scripts/train.py --task Tracking-Flat-A3U-Sonic-v0 --motion_file ./data \
  --num_envs 8192 --max_iterations 100000 --logger tensorboard \
  --run_name a3u_gmt_8gpu --distributed --viz none
```

动作数组全为有限值仍可能包含不合理的初始化跳变。原始 `xsens/20261026.npz`
在首个 20 ms 内根位置跳变 2.84 m，导出的刚体线速度最高约 150 m/s；单卡对照中，
原始文件连续 5 次采样失败，裁去开头 3 帧并重新计算速度后完成两轮训练。
`tools/trim_motion_prefix.py SOURCE DESTINATION --frames 3` 可复现该修复：只写新文件，
保留其余姿态及名称，并记录源文件哈希、裁剪帧数和时长。先备份原数据，再替换训练文件；
已经带有 `prefix_trim` 记录的修复文件不应重复处理。不要通过关闭有限值检查来隐藏异常。

`GMT_VALIDATE_FINITE=1` 检查原始观察、奖励、动作、损失和策略参数，避免观察值清理掩盖
无效数值。运行结果将解析后的配置、关节与刚体布局、TensorBoard 数据、checkpoint、
`iteration_timings.csv`、`startup_timing.json` 和 `training_completion.json` 写入
`logs/rsl_rl/A3U_flat_sonic/`。

```bash
python scripts/summarize_training_timing.py logs/rsl_rl/A3U_flat_sonic/RUN_DIRECTORY
```

计时在各阶段边界同步 CUDA。`compute_s` 包含采样和 PPO 更新；`wall_s` 还包含每轮的
日志记录、验证和循环内保存 checkpoint 的时间。初始化时间单独报告。汇总结果包含全部
迭代，以及排除前 5 轮后的稳定阶段统计。最终 checkpoint 保存和导出时间计入
`learn_wall_s`，不计入逐轮 CSV。首次编译内核会使全新缓存下的运行慢于后续运行。
报告耗时时应说明内核是否已缓存。

## 使用 Newton 播放

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 1 --load_run RUN_DIRECTORY --checkpoint model_49.pt \
  --max_steps 1000 --skip_export --viz kit \
  --video --video_length 1000 \
  physics=newton_mjwarp renderer=isaacsim_rtx
```

`RUN_DIRECTORY` 是带时间戳的目录名，而非完整路径。由于迭代编号从零开始，最终
checkpoint 为 `model_49.pt`。若需持续交互播放，省略 `--max_steps` 和视频相关参数。
`--skip_export` 仅跳过可选的 ONNX 导出，不会跳过策略加载或推理。播放时会将明确的关节、
刚体顺序及动作维度与 `robot_layout.json` 比较，不匹配则直接报错。播放模式会禁用训练时的
推力扰动。Kit 相机会跟随机器人，因此在这条 17 米轨迹上重新采样动作时，机器人不会移出画面。

经过 50 次迭代的 checkpoint 可能频繁跌倒和重置。验收检查运行流程和数值有效性，
不代表动作已经收敛。

## 冷启动编译耗时分析

如需在不清除常用缓存的情况下单独测量首次编译 Warp 模块的时间，请选择一个空目录，
并用分析脚本包装同一条训练命令：

```bash
WARP_CACHE_PATH="$PWD/logs/a3u_cold_cache_new" GMT_VALIDATE_FINITE=1 \
  python scripts/profile_warp_compile.py --output logs/a3u_compile.json -- \
  scripts/train.py --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 4096 --max_iterations 50 --logger tensorboard \
  --run_name a3u_cold --viz none
```

此分析脚本针对已验证的 Warp 1.16 API。只有在编译新模块时才记录代码生成和模块构建
耗时，不计缓存查询时间。该时间已包含在启动阶段及可能的前几轮迭代中，不能再额外加到
整个进程的总耗时上。
