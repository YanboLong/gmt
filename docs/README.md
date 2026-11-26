# GMT 文档

项目文档统一放在 `docs/`；实验配置保留在 `config/`。

- [训练命令](train.md)与[统一实验配置](../config/a3u/README.md)：v0/v1 共用 `config/a3u/training.yaml`，数据及权重位于 `data`。
- [DLC 多节点训练](sonic_v1_dlc.md)与[DSW 部署](dsw_private_runtime.md)。
- [写盘失败恢复](storage_recovery.md)与[自包含压缩 checkpoint v2](checkpoint_v2.md)。
- [NPZ 字段精简](npz_field_pruning.md)、[地面修复](motion_ground_repair.md)。
- [SwanLab 日志](swanlab.md)与[RKNN 导出](rknn_export.md)。
- [A3U 训练](a3u_training.md)、[验收](a3u_acceptance.md)与[被动脚趾](a3u_passive_feet.md)。
- [SuperMimic](a3u_supermimic.md)、[GMT 对照](a3u_supermimic_gmt.md)、[深度输入](a3u_supermimic_depth.md)与[代码布局](supermimic_layout.md)。
- [2026-10-31 性能对照](performance_20261031.md)：配套 CSV、JSON、PNG、SVG 位于同名子目录。
