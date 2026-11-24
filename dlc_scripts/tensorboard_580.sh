#!/usr/bin/env bash
# Run inside DSW 580 tmux; use the same run names as tensorboard --logdir.
set -eu

GMT_TB_PYTHON="${GMT_TB_PYTHON:-/mnt/workspace/yanbo/envs/gmt_newton/bin/python}"
GMT_TB_LOGDIR="${GMT_TB_LOGDIR:-/mnt/workspace/yanbo/src/gmt/logs/rsl_rl/}"
GMT_TB_PORT="${GMT_TB_PORT:-6007}"
GMT_TB_LOAD_FAST="${GMT_TB_LOAD_FAST:-true}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

case "$GMT_TB_LOAD_FAST" in
  true)
    GMT_TB_RELOAD_THREADS="${GMT_TB_RELOAD_THREADS:-4}"
    if [[ ! "$GMT_TB_RELOAD_THREADS" =~ ^[1-9][0-9]*$ ]]; then
      echo "GMT_TB_RELOAD_THREADS must be a positive integer" >&2
      exit 2
    fi
    # Cap this monitoring process's Rust reload pool; do not change training.
    export RAYON_NUM_THREADS="$GMT_TB_RELOAD_THREADS"
    # An explicit binary keeps this fix separate from the shared Python and
    # training environments. Never silently fall back to the unpatched server.
    GMT_TB_DATA_SERVER_BINARY="${GMT_TB_DATA_SERVER_BINARY:-$SCRIPT_DIR/_tensorboard_fast/rustboard}"
    if [[ ! -x "$GMT_TB_DATA_SERVER_BINARY" ]]; then
      echo "Missing patched TensorBoard data server: $GMT_TB_DATA_SERVER_BINARY" >&2
      echo "Build it with tools/tensorboard_fast/build.sh, or explicitly set GMT_TB_LOAD_FAST=false." >&2
      exit 1
    fi
    export TENSORBOARD_DATA_SERVER_BINARY="$GMT_TB_DATA_SERVER_BINARY"
    echo "[GMT TensorBoard] Rust retry reader: $TENSORBOARD_DATA_SERVER_BINARY; CRC verification enabled; reload threads=$RAYON_NUM_THREADS"
    exec "$GMT_TB_PYTHON" -m tensorboard.main \
      --logdir "$GMT_TB_LOGDIR" \
      --window_title gmt-32 \
      --host 127.0.0.1 \
      --port "$GMT_TB_PORT" \
      --load_fast=true \
      --extra_data_server_flags=--checksum \
      --reload_interval 5 \
      "$@"
    ;;
  false)
    exec "$GMT_TB_PYTHON" "$SCRIPT_DIR/tensorboard_cpfs.py" \
      --logdir "$GMT_TB_LOGDIR" \
      --window_title gmt-32 \
      --host 127.0.0.1 \
      --port "$GMT_TB_PORT" \
      --load_fast=false \
      --reload_interval 5 \
      "$@"
    ;;
  *)
    echo "GMT_TB_LOAD_FAST must be true or false, got: $GMT_TB_LOAD_FAST" >&2
    exit 2
    ;;
esac
