# A3U 动作穿地修正

`tools/repair_motion_ground.py` 在 CPU 上修正 NPZ 中的地面穿透，使用本仓库训练用
`a3u_29dof.usd` 的碰撞几何和 URDF 关节链。输入目录、备份目录和输出目录必须互不包含。
工具只生成修正后的副本；输入文件不会被覆盖。

```bash
# 使用已有 GMT Python 环境。缺少离线处理依赖时：
python -m pip install -r tools/requirements-motion-repair.txt

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python tools/repair_motion_ground.py \
  --data tmp/data_filter \
  --output tmp/data_filter_repair/staged \
  --backup tmp/data_filter_backups/original
```

可用 `--pattern 'kneeling*.npz'` 只处理指定名称。输出目录中的 `repair_report.json`
记录输入/输出 SHA-256、备份位置、最小离地高度、脚部接触点偏移以及修正的速度幅值。

## 修正方式

- 全身碰撞体对 `z=0` 地面检查，目标间隙为 2 mm。
- 原穿透超过 3 cm 时，联合优化根部高度和 12 个腿部关节。约束关节范围、根部和关节
  修正量的速度，用轨迹一阶、二阶差分抑制突变；对原脚部接触点施加位置保持代价。
- 轻微穿透使用最小平滑高度修正。原本无穿透的动作保持原文件字节不变。
- 检查采样帧，以及每对相邻帧间 25%、50%、75% 的关节/位置线性插值与姿态球面插值。
- 写入前按 float32 再次检查碰撞及腿部关节范围。
- 修改位姿后重新计算所有跟踪连杆的位置、朝向、线速度、角速度及关节速度。
  线速度明确标注为 `body_velocity_reference=link`，同时更新 `root_pos`、`root_rot`、
  `floor_correction`、`min_collision_height`、`min_foot_height`。
- 上游重定向的 `ik_position_error` 已不代表修正后的姿态，因此保存在
  `ground_repair_original_ik_position_error`；其他 `ground_repair_*` 字段保留修正量和来源。

该操作检查的是**地面几何穿透**。它不重建 LAFAN1 obstacles 中缺失的障碍物，
也不证明自碰撞、接触摩擦、力矩限制或动态平衡全部合格。脚部接触位置使用软约束，
需要结合报告中的偏移量检查动作。优化后的动作仍应保持隔离，经过播放和控制测试后再决定是否加入训练。

## 独立复核

```bash
python tools/audit_motion_data.py \
  --data tmp/data_filter_repair/staged \
  --output reports/motion_ground_repair/after --workers 1

python -m unittest discover -s tests -p 'test_motion*.py' -v
```

处理后的 NPZ 仍然使用原来的关节名、连杆名、帧率和帧数。
