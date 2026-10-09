# Isaac Lab 3.0 常用命令（当前仓库）
# 启动：uv run --extra isaacsim python ...
# 默认物理/渲染：Newton（physics=newton_mjwarp renderer=newton_renderer）
# 切 PhysX：physics=isaacsim_physx renderer=isaacsim_rtx
# 可视化：--viz none | newton_gl | kit | viser
# --headless 是 2.x 残留，会被忽略；无界面请用 --viz none
# 机器人 CLI：--robot g1 | mirax2.1（别名 mirax2_1）
#
# 现有 gym 任务：
#   Tracking-Flat-MIRAX2.1-v0
#   Tracking-Flat-MIRAX2.1-Wo-State-Estimation-v0
#   Tracking-Flat-MIRAX2.1-Sonic-v0

# 0. URDF -> USD（mirax2.1 默认 spawn 已是 usd/mirax2_1.usd）
uv run --extra isaacsim python scripts/convert_urdf_to_usd.py --robot mirax2.1

# 1. 动作预处理
uv run --extra isaacsim python scripts/csv_to_npz.py \
  --input_file ./example/dance1_subject2.csv --input_fps 30 --viz none

uv run --extra isaacsim python scripts/pkl_to_npz.py \
  --input_file ./example/12_04_poses_processed.pkl --input_fps 30 \
  --output_file ./example/12_04_poses_processed.npz --robot g1 --viz none

# 2. 回放 npz
uv run --extra isaacsim python scripts/replay_npz.py \
  --motion_file ./example/dance1_subject2.npz --robot g1 --viz kit

uv run --extra isaacsim python scripts/replay_npz.py \
  --motion_file ./data/mirax2.1/some_motion.npz --robot mirax2.1 --viz newton_gl

# 3. 配置冒烟（不进训练循环）
uv run --extra isaacsim python scripts/smoke_env.py \
  --task Tracking-Flat-MIRAX2.1-Sonic-v0 --motion_file ./data/mirax2.1/some_motion.npz \
  --num_envs 16 --viz none

# 4. 训练
uv run --extra isaacsim python scripts/rsl_rl/train.py \
  --task Tracking-Flat-MIRAX2.1-Sonic-v0 --motion_file ./data/mirax2.1/classification_motion_beyond/ \
  --num_envs 4096 --logger tensorboard --run_name gmt --viz none

# 多卡（只用物理 GPU 4–7 时先 export）
# export GMT_DIST_PHYSICAL_GPUS=4,5,6,7
# uv run --extra isaacsim python -m torch.distributed.run --standalone --nproc_per_node=4 \
#   scripts/rsl_rl/train.py --task Tracking-Flat-MIRAX2.1-Sonic-v0 \
#   --motion_file ./data/mirax2.1/classification_motion_beyond/ \
#   --num_envs 4096 --logger tensorboard --run_name gmt --distributed --viz none

# 切 PhysX
# uv run --extra isaacsim python scripts/rsl_rl/train.py \
#   --task Tracking-Flat-MIRAX2.1-Sonic-v0 --motion_file ./data/mirax2.1/some_motion.npz \
#   --viz none physics=isaacsim_physx renderer=isaacsim_rtx

# 5. 播放
uv run --extra isaacsim python scripts/rsl_rl/play.py \
  --task Tracking-Flat-MIRAX2.1-Sonic-v0 --motion_file ./data/mirax2.1/some_motion.npz \
  --load_run 2026-05-20_17-10-17_gmt --num_envs 2 --viz newton_gl

# 6. 导出 Sonic ONNX（不启仿真）
uv run --extra isaacsim python scripts/rsl_rl/export_sonic_onnx.py \
  --task Tracking-Flat-MIRAX2.1-Sonic-v0 \
  --checkpoint logs/rsl_rl/MIRAX2.1_flat_sonic/<run>/model_30000.pt
