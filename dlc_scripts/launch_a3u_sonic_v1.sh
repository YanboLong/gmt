#!/usr/bin/env bash
# Run once per DLC node. The S0 CPFS dataset stays mounted at /cpfs01/user/S0.
set -euo pipefail

# Always launch this checkout using its YAML (or explicit CLI arguments), not
# code/resume settings inherited from an older image or shell session. This
# does not disable auto_resume: same-job recovery is still resolved by YAML.
for variable in GMT_CODE GMT_AUTO_RESUME_RUN GMT_RESUME_RUN GMT_CHECKPOINT GMT_INIT_CHECKPOINT; do
  if [[ -v "$variable" ]]; then
    printf 'Ignoring inherited %s; use training.yaml or explicit CLI arguments.\n' "$variable" >&2
  fi
  unset "$variable"
done

export GMT_CPFS="${GMT_CPFS:-/cpfs01/user/S0}"
export GMT_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GMT_PYTHON="${GMT_PYTHON:-$GMT_CPFS/yanbo/envs/gmt_newton/bin/python}"
# One YAML describes the experiment, including its indexed data and weights.
if [[ -n "${GMT_MOTION_INDEX:-}" || -n "${GMT_SAMPLING_CONFIG:-}" || -n "${GMT_DATA_CONFIG:-}" ]]; then
  echo "请移除旧配置变量；统一使用 GMT_TRAINING_CONFIG 和 training.yaml 中的 data/run_name/resume_run" >&2
  exit 1
fi
GMT_TRAINING_CONFIG="${GMT_TRAINING_CONFIG:-$GMT_CODE/config/a3u/training.yaml}"
export GMT_RKNN_PYTHON="${GMT_RKNN_PYTHON:-$GMT_CPFS/yanbo/miniconda3/envs/rknn/bin/python}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export GMT_DIST_TIMEOUT_SECONDS="${GMT_DIST_TIMEOUT_SECONDS:-7200}"

test -x "$GMT_PYTHON" || { echo "找不到 Python：$GMT_PYTHON"; exit 1; }
test -f "$GMT_CODE/scripts/train_dlc.py" || {
  echo "代码目录缺少训练入口：$GMT_CODE/scripts/train_dlc.py"
  exit 1
}
test -x "$GMT_RKNN_PYTHON" || { echo "找不到独立 RKNN 转换环境：$GMT_RKNN_PYTHON"; exit 1; }
test -s "$GMT_TRAINING_CONFIG" || {
  echo "找不到实验配置：$GMT_TRAINING_CONFIG"
  exit 1
}

# 保留当前挂载，为已有 Python 环境中的固定路径建立兼容链接。
"$GMT_PYTHON" - <<'PY'
import json
import os
from pathlib import Path
import tempfile

cpfs = Path(os.environ["GMT_CPFS"])
if not cpfs.is_mount():
    raise SystemExit(f"CPFS 尚未挂载：{cpfs}")
if not (cpfs / "yanbo").is_dir():
    raise SystemExit(f"缺少共享目录：{cpfs / 'yanbo'}")
workspace = Path("/mnt/workspace")
workspace.mkdir(parents=True, exist_ok=True)
alias = workspace / "yanbo"
if alias.exists() or alias.is_symlink():
    if not alias.exists() or not os.path.samefile(alias, cpfs / "yanbo"):
        raise SystemExit(f"{alias} 指向其他位置，已停止，未覆盖")
else:
    alias.symlink_to(cpfs / "yanbo", target_is_directory=True)

# 共享副本会被所有节点读取；原子更新挂载路径，避免并发读取半个 JSON。
marker = Path(os.environ["GMT_CODE"]) / ".dsw-runtime.json"
if marker.exists():
    config = json.loads(marker.read_text())
    if config["shared_mount"] != str(cpfs):
        config["shared_mount"] = str(cpfs)
        with tempfile.NamedTemporaryFile(mode="w", dir=marker.parent, prefix=".runtime-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        try:
            temporary.replace(marker)
        finally:
            temporary.unlink(missing_ok=True)
PY

# Validate configuration before starting 32 processes. This helper imports no
# torch/simulator; environment overrides are resolved identically in workers.
GMT_LOGS="$("$GMT_PYTHON" "$GMT_CODE/scripts/_training_config.py" --config "$GMT_TRAINING_CONFIG" --print-log-root "$@")"

# 每个节点单独落盘控制台输出；TensorBoard 和模型仍由训练入口管理。
GMT_CONSOLE_DIR="$GMT_LOGS/_dlc_console/${MASTER_ADDR:?DLC 未设置 MASTER_ADDR}"
GMT_CONSOLE_LOG="$GMT_CONSOLE_DIR/node_${RANK:?DLC 未设置 RANK}.log"
exec > >("$GMT_PYTHON" "$GMT_CODE/tools/resilient_tee.py" "$GMT_CONSOLE_LOG") 2>&1
date -Iseconds
printf 'Code: %s\nTraining config: %s\nConsole log: %s\n' \
  "$GMT_CODE" "$GMT_TRAINING_CONFIG" "$GMT_CONSOLE_LOG"
cd "$GMT_CODE"

# Fail early if the shared converter cannot run in this image. It never imports
# Toolkit2 into the training environment, and never installs dependencies here.
CUDA_VISIBLE_DEVICES="" "$GMT_RKNN_PYTHON" -I tools/convert_onnx_to_rknn.py --check-install

exec "$GMT_PYTHON" scripts/train_dlc.py \
  --nnodes "${WORLD_SIZE:?DLC 未设置 WORLD_SIZE}" \
  --node-rank "${RANK:?DLC 未设置 RANK}" \
  --nproc-per-node "${NPROC_PER_NODE:?DLC 未设置 NPROC_PER_NODE}" \
  --master-addr "$MASTER_ADDR" \
  --master-port "${MASTER_PORT:?DLC 未设置 MASTER_PORT}" \
  --log-root "$GMT_LOGS" \
  -- \
  --config "$GMT_TRAINING_CONFIG" \
  --viz none \
  "$@"
