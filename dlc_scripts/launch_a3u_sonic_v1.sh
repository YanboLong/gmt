#!/usr/bin/env bash
# Run once per DLC node. The S0 CPFS dataset stays mounted at /cpfs01/user/S0.
set -euo pipefail

export GMT_CPFS="${GMT_CPFS:-/cpfs01/user/S0}"
export GMT_CODE="${GMT_CODE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
GMT_PYTHON="${GMT_PYTHON:-$GMT_CPFS/yanbo/envs/gmt_newton/bin/python}"
GMT_LOGS="${GMT_LOGS:-$GMT_CPFS/yanbo/src/gmt/logs/rsl_rl}"
GMT_MOTION_INDEX="${GMT_MOTION_INDEX:-$GMT_CPFS/yanbo/src/gmt/data/a3u_all_v1v4_equal.json}"
GMT_SAMPLING_CONFIG="${GMT_SAMPLING_CONFIG:-$GMT_CODE/config/a3u/sampling/nativepool_v1.yaml}"
export GMT_RKNN_PYTHON="${GMT_RKNN_PYTHON:-$GMT_CPFS/yanbo/miniconda3/envs/rknn/bin/python}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export GMT_AUTO_RESUME="${GMT_AUTO_RESUME:-0}"
if [[ "$GMT_AUTO_RESUME" == 1 && -z "${GMT_AUTO_RESUME_RUN:-}" ]]; then
  echo "GMT_AUTO_RESUME=1 requires a stable GMT_AUTO_RESUME_RUN directory name" >&2
  exit 1
fi
export GMT_DIST_TIMEOUT_SECONDS="${GMT_DIST_TIMEOUT_SECONDS:-7200}"

test -x "$GMT_PYTHON" || { echo "找不到 Python：$GMT_PYTHON"; exit 1; }
test -f "$GMT_CODE/scripts/train_dlc.py" || {
  echo "代码目录缺少训练入口：$GMT_CODE/scripts/train_dlc.py"
  exit 1
}
test -s "$GMT_SAMPLING_CONFIG" || { echo "找不到采样配置：$GMT_SAMPLING_CONFIG"; exit 1; }
test -x "$GMT_RKNN_PYTHON" || { echo "找不到独立 RKNN 转换环境：$GMT_RKNN_PYTHON"; exit 1; }
test -s "$GMT_MOTION_INDEX" || {
  echo "动作索引尚未生成完成：$GMT_MOTION_INDEX"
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

# 每个节点单独落盘控制台输出；TensorBoard 和模型仍由训练入口管理。
GMT_CONSOLE_DIR="$GMT_LOGS/_dlc_console/${MASTER_ADDR:?DLC 未设置 MASTER_ADDR}"
GMT_CONSOLE_LOG="$GMT_CONSOLE_DIR/node_${RANK:?DLC 未设置 RANK}.log"
exec > >("$GMT_PYTHON" "$GMT_CODE/tools/resilient_tee.py" "$GMT_CONSOLE_LOG") 2>&1
date -Iseconds
printf 'Code: %s\nMotion index: %s\nSampling config: %s\nConsole log: %s\n' \
  "$GMT_CODE" "$GMT_MOTION_INDEX" "$GMT_SAMPLING_CONFIG" "$GMT_CONSOLE_LOG"
cd "$GMT_CODE"

# Fail early if the shared converter cannot run in this image. It never imports
# Toolkit2 into the training environment, and never installs dependencies here.
CUDA_VISIBLE_DEVICES="" "$GMT_RKNN_PYTHON" -I tools/convert_onnx_to_rknn.py --check-install

# Resume model/optimizer/iteration with today's index and sampling config. The
# runner restores compatible sampling statistics and rebuilds incompatible ones.
resume_args=(--resume false)
if [[ -n "${GMT_RESUME_RUN:-}" ]]; then
  resume_args=(--resume true --load_run "$GMT_RESUME_RUN" --checkpoint "${GMT_CHECKPOINT:-model_.*.pt}")
fi

logger_args=()
if [[ -n "${GMT_LOG_PROJECT_NAME:-}" ]]; then
  logger_args+=(--log_project_name "$GMT_LOG_PROJECT_NAME")
fi

exec "$GMT_PYTHON" scripts/train_dlc.py \
  --nnodes "${WORLD_SIZE:?DLC 未设置 WORLD_SIZE}" \
  --node-rank "${RANK:?DLC 未设置 RANK}" \
  --nproc-per-node "${NPROC_PER_NODE:?DLC 未设置 NPROC_PER_NODE}" \
  --master-addr "$MASTER_ADDR" \
  --master-port "${MASTER_PORT:?DLC 未设置 MASTER_PORT}" \
  --log-root "$GMT_LOGS" \
  -- \
  --task Tracking-Flat-A3U-Sonic-v1 \
  --motion_file "$GMT_MOTION_INDEX" \
  --num_envs "${GMT_NUM_ENVS:-12288}" \
  --max_iterations "${GMT_MAX_ITERATIONS:-100000}" \
  --run_name "${GMT_RUN_NAME:-a3u_sonic_v1_nativepool_v1v4_equal_12288}" \
  --logger "${GMT_LOGGER:-tensorboard}" \
  "${logger_args[@]}" \
  --viz none \
  "${resume_args[@]}" \
  env.commands.motion.max_motions_per_rank=1024 \
  env.commands.motion.max_frames_per_rank=4000000 \
  env.commands.motion.pool_sampling_strategy=s0_native \
  env.commands.motion.sampling_config="$GMT_SAMPLING_CONFIG" \
  env.commands.motion.pool_interval_iterations="${GMT_POOL_INTERVAL_ITERATIONS:-250}" \
  env.commands.motion.native_sync_interval_iterations="${GMT_NATIVE_SYNC_INTERVAL_ITERATIONS:-200}" \
  env.commands.motion.load_stagger_seconds=2 \
  "$@"
