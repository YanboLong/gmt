# GMT Sonic / RSL-RL 的 SwanLab 日志

Sonic v0/v1 的 RSL-RL runner 支持 `--logger swanlab`。仅 global rank 0 创建 SDK
会话，每次 PPO 更新合并提交一批标量，step 为全局训练轮数。默认 logger 仍为
TensorBoard；SwanLab 分支不创建 TensorBoard writer，也不生成 tfevents 文件。
SuperMimic 的独立训练器未接入此适配器。

## 安装与启动

在实际执行训练的 Python 环境安装已验证版本；本地代码更新不会自动修改 DLC 镜像或共享 Python 环境：

```bash
python -m pip install 'swanlab==0.10.6'
# 也可通过项目的可选依赖安装：
python -m pip install -e 'source/whole_body_tracking[swanlab]'
```

在线使用前运行 `swanlab login`，或在运行环境设置 `SWANLAB_API_KEY`。
不要把密钥写进启动脚本、配置文件或 Git。

```bash
python scripts/train.py --config config/a3u/training.yaml \
  --logger swanlab --log_project_name GMT --swanlab_mode online --viz none
```

DLC 中使用包含本次改动的代码目录，默认读取其中 `config/a3u/training.yaml`：

```bash
GMT_LOGGER=swanlab GMT_LOG_PROJECT_NAME=GMT SWANLAB_MODE=online \
  bash /path/to/updated-gmt/dlc_scripts/launch_a3u_sonic_v1.sh
```

也可直接在 YAML 设置 `logger: swanlab`、`log_project_name`。首次新实验自动加北京时间，
同一 DLC 任务自动重启保留实际 run；完整续训使用 YAML 的 `resume_run` 与 `checkpoint`。
旧 `GMT_AUTO_RESUME_RUN` 已停用。SwanLab 实验恢复与模型 checkpoint 恢复是两件事；
设置 SwanLab 实验 ID 不会自动加载模型。修改本地仓库不会自动更新远端代码。

YAML 默认从 79000 权重初始化 test03；若想改变初始化/续训方式，应同时调整相应字段，
而不是只更换 logger。数据范围与权重位于同一文件的 `data` 字段，路径按本次运行环境配置。

无账号离线验证可用 `--swanlab_mode offline` 或 `SWANLAB_MODE=offline`。
离线数据可用 SwanLab 官方 `swanlab sync` 工具同步，训练适配器不会自动上传离线测试。

## 参数

- `--logger swanlab` / `GMT_LOGGER=swanlab`：选择 logger，DLC 默认仍为 tensorboard。
- `--log_project_name` / `GMT_LOG_PROJECT_NAME`：项目名，SwanLab 默认 `gmt`。
- `--swanlab_mode`：`online`、`offline`、`disabled`；未指定时读取 `SWANLAB_MODE`，再默认 online。
- `--swanlab_workspace`：目标团队空间，默认个人空间。
- `--swanlab_run_id`：显式实验 ID。默认根据项目、空间、训练目录名及其父目录生成稳定 ID，
  `/mnt/workspace` 与 `/cpfs01/user/S0` 两种挂载路径不会改变 ID。
- `--swanlab_logdir`：SDK 本地文件目录；优先于 `SWANLAB_LOGDIR`，默认 `<训练 run>/swanlab`。
- `GMT_STORAGE_RETRY_SECONDS`：磁盘/SDK 故障重试间隔，默认 30 秒；SDK 重试最短 1 秒。
- `GMT_STORAGE_RESERVE_GB`：写盘失败后的空间恢复探测预留量，默认 2 GiB，沿用 checkpoint 保护。

配置对应 `RslRlOnPolicyRunnerCfg` 的 `swanlab_project`、`swanlab_workspace`、
`swanlab_mode`、`swanlab_run_id`、`swanlab_logdir`。DLC 可以在 shell 脚本后追加上述 CLI 参数。

## 记录与续训行为

奖励、损失、性能、采样以及 Storage 指标沿用原名称；浮点秒数横轴的 `/time` 曲线
不上传，改用 `Perf/elapsed_time_seconds` 随 PPO step 记录。环境/runner/算法/网络配置
在初始化实验时记录，凭证字段被过滤。checkpoint、ONNX/RKNN、CSV 和控制台日志仍由
现有保存逻辑处理，不自动上传大型模型文件。

SDK 使用 `id=稳定ID, resume='allow'`。固定训练 run 自动重启会复用同一个实验；
换一个训练 run 则生成新实验。若回退到比云端曲线更早的 checkpoint，适配器不删除
已上传的未来数据；需要隔离曲线时显式使用新的 `--swanlab_run_id`。

接口依据 [SwanLab init 文档](https://docs.swanlab.cn/api/py-init.html)，验证版本为 0.10.6。

日志调用抛出 ENOSPC/EDQUOT 时会触发现有 StorageGuard；其他 SDK 异常也会告警并退避，
丢弃失败批次、不无限缓存、后续重新初始化会话。训练退出时结束 SDK 会话。
云端初始化的临时网络故障按 SDK 的 `on_online_error='offline'` 降级。
这些措施针对 SDK 调用可见的异常，不是日志零丢失保证，也不改变模型完整保存协议。

## 验证

```bash
PYTHONPATH="$PWD/source/whole_body_tracking" python -m pytest -q tests/test_swanlab_logger.py
GMT_TEST_SWANLAB_SDK=1 PYTHONPATH="$PWD/source/whole_body_tracking" \
  python -m pytest -q tests/test_swanlab_logger.py
```

默认用假 SDK 验证故障和 runner 集成，不需要账号。设置 `GMT_TEST_SWANLAB_SDK=1`
后额外验证真实 SDK 的离线文件写入。测试说明及参数在测试文件开头。
