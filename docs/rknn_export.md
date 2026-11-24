# 训练保存时自动导出 RKNN

GMT/SONIC 的 `MyOnPolicyRunner`、`MotionOnPolicyRunner` 和 SuperMimic 的
`SuperMimicRunner` 都在保存 PT、完成 ONNX 导出后调用仓库内的转换器。
训练仍使用 `python scripts/train.py --task ...`，不需要额外训练参数。

## 一次性安装

本地在 GMT 根目录、Python 3.12 的训练环境中执行：

```bash
python tools/setup_rknn.py
```

本地安装脚本在当前 GMT 仓库内创建 `.venv-rknn/`，安装固定版本的 RKNN Toolkit2 2.3.2、
CPU PyTorch 2.4.0、NumPy 1.26.4 等转换依赖，最后运行依赖检查和 Toolkit 导入检查。
支持 Linux x86_64 训练主机；转换目标为 RK3588，和参考转换脚本一致。
需要联网从 Python 包源下载一次依赖；之后的转换不需要联网、其他代码仓库或开发板。
转换代码、依赖清单和安装入口都在 GMT 内，不引用 `a3_deploy` 或临时目录的 Python 环境。

580 使用 CPFS 上独立的 Conda 环境 `/mnt/workspace/yanbo/miniconda3/envs/rknn`。
先创建 Python 3.12 环境，再在已同步的服务器运行副本中安装依赖：

```bash
/mnt/workspace/yanbo/miniconda3/bin/conda create -y \
  -p /mnt/workspace/yanbo/miniconda3/envs/rknn python=3.12 pip 'setuptools<81'
cd /opt/yanbo/gmt
/mnt/workspace/yanbo/miniconda3/envs/rknn/bin/python tools/setup_rknn.py
```

训练导出器优先读取绝对路径环境变量 `GMT_RKNN_PYTHON`。DLC 启动脚本默认将其设为
`/cpfs01/user/S0/yanbo/miniconda3/envs/rknn/bin/python`，因此共享代码副本即使没有
`.dsw-runtime.json`，也不会错误地查找副本里的 `.venv-rknn`。启动时先验证转换环境可导入，
不会在训练过程中安装或升级依赖。可通过该变量指定其他独立转换环境；显式路径无效时直接报告错误。

未设置该变量时，训练导出器按 `.dsw-runtime.json` 识别 DSW 部署：
有部署标记时使用上述 Conda 环境，无标记的本地仓库使用 `.venv-rknn`。
安装入口 `setup_rknn.py` 仍按部署标记选择安装目标，不会因训练环境变量而改写另一环境。
DSW 缺少 Conda 环境时明确报错，不会退回仓库内的虚拟环境或修改训练环境。
训练启动命令不变，不需要 `conda activate rknn`。转换日志和 manifest 会记录实际解释器路径。

环境与代码分开维护：只在服务器安装转换依赖；源码始终在本地修改，然后执行
`bash tools/sync_dsw.sh --apply` 同步到 `/opt/yanbo/gmt`。
同步不会传输本地 `.venv-rknn`，也不会删除或重建 CPFS 上的 `rknn` 环境。
现有同步脚本要求先停止训练；已启动的进程不会自动加载修改后的导出代码。
该环境随 CPFS 保存，恢复运行副本后可复用；若更换服务器的系统或架构，需要重新验证环境。

**不要把 `tools/requirements-rknn.txt` 安装进训练环境。** Toolkit2 的 NumPy/PyTorch
版本要求与当前训练环境冲突，所以转换器通过独立 CPU 子进程运行。训练继续使用原来的
Python 环境。`.venv-rknn` 已加入 `.gitignore`；本地更换机器后重新执行安装命令。

## 文件位置和保留规则

每次 PT 保存后，对本次实际导出的 ONNX 执行转换。结果和 ONNX 同在该 run 的 `exported/` 下：

```text
logs/rsl_rl/<experiment>/<run>/exported/
  policy.rknn          # 最新全模型，SuperMimic 同样使用这个固定名字
  gmt_encoder.rknn     # 当前任务导出 encoder ONNX 时生成
  gmt_decoder.rknn     # 当前任务导出 decoder ONNX 时生成
  supermimic_encoder.rknn  # SuperMimic 的参考目标编码器
  supermimic_decoder.rknn  # SuperMimic 的动作解码器
  rknn_manifest.json  # 最新成功版本的 checkpoint、源 ONNX/RKNN SHA256 和数值校验结果
  rknn_export.log     # 最近一次转换尝试的完整输出；每次覆盖
```

每类模型仅保留最新一份 RKNN，不生成 `model_1000.rknn`、`model_2000.rknn` 等历史副本。
SuperMimic 的 ONNX 同样使用固定的 `policy.onnx`、`supermimic_encoder.onnx`、
`supermimic_decoder.onnx`，每次成功保存替换为最新一组；PT 保留规则不变。
转换器只接收本次导出的文件清单，不扫描旧 ONNX 混入本次保存。

完整模型及各分段模型全部转换、校验成功后，才逐个原子替换对应 RKNN，再更新 manifest。
转换失败会在训练终端发出 `[WARN] RKNN export failed`，保留之前成功的整套 RKNN 和 manifest，
PT/ONNX 正常保留，训练继续。此时以 manifest 中的 checkpoint 为准，不能把旧 RKNN 当成最新 PT。
缺少转换环境时也会明确提示安装命令。

## 转换和验证

沿用参考脚本的非 INT8 转换方式：`target_platform="rk3588"`、`do_quantization=False`。
Toolkit 可使用 FP16 计算，因此不保证与 ONNX FP32 逐位相同；不添加动作裁剪、滤波或控制逻辑。

SuperMimic 单独禁用 Toolkit2 2.3.2 的 `remove_reshape_after_div` 编译融合规则：
归一化均值仍为零的初始 checkpoint 会触发该规则内部的越界异常。禁用后保留原算子及其计算，
实际编译选项也记录在 manifest 中。

转换前提取 action/token 依赖的子图，去掉与策略无关的 `time_step` 和内嵌动作回放输出；
用 ONNX Runtime 检查子图与原图一致，再在 Toolkit2 的 PC 模拟器中检查 RKNN 输出。
维度由 ONNX 读取，支持 GMT/SONIC full、encoder、decoder 和 SuperMimic 的
`observations[1,1720] → actions[1,29]`。SuperMimic split 使用
`cmd_flat[1,730] → motion_token[1,32]` 和
`proprio_flat[1,990] + motion_token[1,32] → actions[1,29]`，均包含对应归一化层。
转换器按文件中的实际接口读取维度。

默认使用 5 组可复现的合成输入：全零和 4 组不同尺度的随机输入。普通输出比较阈值沿用
`atol=0.02, rtol=0.02`；SONIC `encoded_tokens` 使用 `atol=0.0625, rtol=0`。
这些是格式和数值冒烟检查，不能代替真实观测数据、开发板推理或机器人闭环验证。

转换同步发生在 checkpoint 保存期间，会增加保存耗时，不占用训练 GPU。
已启动的训练进程不会热加载代码；下次从 checkpoint 恢复或启动新任务后，自动导出才生效。

## 手动转换已有 ONNX

本地：

```bash
.venv-rknn/bin/python -I tools/convert_onnx_to_rknn.py \
  logs/rsl_rl/<experiment>/<run>/exported/policy.onnx \
  --output logs/rsl_rl/<experiment>/<run>/exported/policy.rknn --overwrite
```

580（在 `/opt/yanbo/gmt` 下）：

```bash
/mnt/workspace/yanbo/miniconda3/envs/rknn/bin/python -I tools/convert_onnx_to_rknn.py \
  logs/rsl_rl/<experiment>/<run>/exported/policy.onnx \
  --output logs/rsl_rl/<experiment>/<run>/exported/policy.rknn --overwrite
```

手动转换会另外输出 `<name>.rknn.json` 作为单文件校验报告；训练保存流程将各报告合并到
`rknn_manifest.json`。可传 `--inputs-dir <directory>` 使用对应 `<ONNX文件名去后缀>.npz`
中的实际输入张量（键名和形状必须与提取后的子图匹配）。
