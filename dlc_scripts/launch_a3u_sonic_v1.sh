#!/usr/bin/env bash
# Run once per DLC node. The S0 CPFS dataset stays mounted at /cpfs01/user/S0.
set -euo pipefail

export GMT_CPFS=/cpfs01/user/S0
export GMT_CODE="${GMT_CODE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
GMT_PYTHON="$GMT_CPFS/yanbo/envs/gmt_newton/bin/python"
GMT_LOGS="$GMT_CPFS/yanbo/src/gmt/logs/rsl_rl"
GMT_MOTION_INDEX="$GMT_CPFS/yanbo/src/gmt/data/a3u_all.json"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export GMT_DIST_TIMEOUT_SECONDS="${GMT_DIST_TIMEOUT_SECONDS:-7200}"

test -x "$GMT_PYTHON" || { echo "找不到 Python：$GMT_PYTHON"; exit 1; }
test -f "$GMT_CODE/scripts/train_dlc.py" || {
  echo "镜像尚未包含新版 GMT，请更新镜像后重试"
  exit 1
}
test -s "$GMT_MOTION_INDEX" || {
  echo "动作索引尚未生成完成：$GMT_MOTION_INDEX"
  exit 1
}

# 保留当前挂载，为已有 Python 环境中的固定路径建立兼容链接。
"$GMT_PYTHON" - <<'PY'
import json
import os
from pathlib import Path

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

# 仅调整容器内的运行标记，保留就绪状态及数据、日志校验。
marker = Path(os.environ["GMT_CODE"]) / ".dsw-runtime.json"
if marker.exists():
    config = json.loads(marker.read_text())
    config["shared_mount"] = str(cpfs)
    marker.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
PY

# 每个节点单独落盘控制台输出；TensorBoard 和模型仍由训练入口管理。
GMT_CONSOLE_DIR="$GMT_LOGS/_dlc_console/${MASTER_ADDR:?DLC 未设置 MASTER_ADDR}"
mkdir -p "$GMT_CONSOLE_DIR"
GMT_CONSOLE_LOG="$GMT_CONSOLE_DIR/node_${RANK:?DLC 未设置 RANK}.log"
exec > >(tee -a "$GMT_CONSOLE_LOG") 2>&1
date -Iseconds
printf 'Motion index: %s\nConsole log: %s\n' "$GMT_MOTION_INDEX" "$GMT_CONSOLE_LOG"
cd "$GMT_CODE"

# Optional explicit resume. A changed pool contract requires a separate opt-in.
resume_args=()
if [[ -n "${GMT_RESUME_RUN:-}" ]]; then
  resume_args+=(--resume --load_run "$GMT_RESUME_RUN" --checkpoint "${GMT_CHECKPOINT:-model_.*.pt}")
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
  --num_envs 12288 \
  --max_iterations 100000 \
  --run_name a3u_sonic_v1_poolfix_12288 \
  --logger tensorboard \
  --viz none \
  "${resume_args[@]}" \
  env.commands.motion.max_motions_per_rank=1024 \
  env.commands.motion.max_frames_per_rank=4000000 \
  env.commands.motion.pool_replacement_fraction=0.25 \
  env.commands.motion.pool_resume_replan="${GMT_POOL_RESUME_REPLAN:-false}" \
  env.commands.motion.pool_interval_iterations=500 \
  env.commands.motion.load_stagger_seconds=2 \
  "$@"
