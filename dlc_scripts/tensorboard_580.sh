#!/usr/bin/env bash
# Run inside DSW 580 tmux; use the same run names as tensorboard --logdir.
set -eu

GMT_TB_PYTHON="${GMT_TB_PYTHON:-/mnt/workspace/yanbo/envs/gmt_newton/bin/python}"
GMT_TB_LOGDIR="${GMT_TB_LOGDIR:-/mnt/workspace/yanbo/src/gmt/logs/rsl_rl/}"
GMT_TB_PORT="${GMT_TB_PORT:-6007}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "$GMT_TB_PYTHON" "$SCRIPT_DIR/tensorboard_cpfs.py" \
  --logdir "$GMT_TB_LOGDIR" \
  --window_title gmt-32 \
  --host 127.0.0.1 \
  --port "$GMT_TB_PORT" \
  --load_fast=false \
  --reload_interval 5 \
  "$@"
