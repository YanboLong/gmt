#!/usr/bin/env bash
# Single-GPU, fixed reference set; run separately from training.
set -euo pipefail
GMT_CPFS="${GMT_CPFS:-/cpfs01/user/S0}"
GMT_CODE="${GMT_CODE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
GMT_PYTHON="$GMT_CPFS/yanbo/envs/gmt_newton/bin/python"
export GMT_TRAINING_LOG_ROOT="$GMT_CPFS/yanbo/src/gmt/logs/rsl_rl"
export PYTHONUNBUFFERED=1
test "$#" -ge 2 || { echo "Usage: bash $0 RUN_NAME model_NNNN.pt [extra play arguments]"; exit 2; }
run="$1"
checkpoint="$2"
shift 2
cd "$GMT_CODE"
exec "$GMT_PYTHON" scripts/rsl_rl/play.py \
  --task Tracking-Flat-A3U-Sonic-v1 --load_run "$run" --checkpoint "$checkpoint" \
  --motion_file "$GMT_CPFS/yanbo/src/gmt/data/a3u_eval_fixed_v1.json" \
  --num_envs 384 --seed 20261113 --eval_steps 500 --skip_export --viz none \
  env.commands.motion.play_mode=true \
  env.commands.motion.fixed_eval_assignments=true \
  env.commands.motion.max_motions_per_rank=96 \
  env.commands.motion.max_frames_per_rank=4000000 \
  "$@"
