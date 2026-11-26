# Disk-full recovery for distributed PPO

The v1 DLC launcher supports a stable recovery run. On first launch it verifies
an explicit complete v2 bootstrap checkpoint and all sampling sidecars. Convert
older pooled checkpoints first using [the offline v2 converter](checkpoint_v2.md).
Later restarts
prefer the highest complete checkpoint in the stable run; corrupt/incomplete
newer checkpoints are ignored. It never silently starts from random weights.

```bash
env -u GMT_CODE \
  GMT_AUTO_RESUME=1 \
  GMT_AUTO_RESUME_RUN=2026-11-20_gmt_test02_storage_safe_resume26500 \
  GMT_RESUME_RUN=2026-11-17_18-24-42_gmt_test02_32gpu_12288_native_pool \
  GMT_CHECKPOINT=model_26500.pt \
  GMT_NUM_ENVS=12288 \
  GMT_POOL_INTERVAL_ITERATIONS=250 \
  bash /cpfs01/user/S0/yanbo/src/gmt/test_32_gpu/gmt-test02-20261117-nativepool-v1/dlc_scripts/launch_a3u_sonic_v1.sh
```

Use 4 DLC nodes with 8 GPUs each. Do not run two jobs using the same stable run
at the same time. Keep the bootstrap environment variables in the command: they
are fallback inputs, not a request to rewind on every restart. In automatic
recovery mode `--max_iterations` is the total target, default 100000, so repeated
restarts do not extend the target. Resume of model_26500 starts at update 26501.
Deploy the updated code before using the command; the launcher reads its
`config/a3u/data.yaml`, or an explicit `GMT_DATA_CONFIG`. It does not use the old
separate index/sampling environment variables.

Checkpoints stage the model and all rank-local sampling state in a temporary
`pending-model_.../` directory. Every rank votes after preparation, writing and commit.
Only after all members are written and flushed is the complete `model_N/` directory
atomically published, containing the model, rank states and visible `complete.json`
with member sizes and SHA-256 checksums. Existing flat v2 checkpoints remain readable. The previous complete
checkpoint is never overwritten. Optional ONNX/RKNN export runs after commit.
A disk-full error from one rank makes all ranks skip the save; other failures
(e.g. invalid state, permissions, CUDA or collectives) are not hidden.

ENOSPC and EDQUOT in TensorBoard, timing CSV, sampling CSV, motion-pool receipts,
startup/provenance output and console-file mirroring pause those optional writes.
DLC stdout remains active. No unbounded in-memory log backlog is accumulated;
missing log samples are not replayed. The TensorBoard writer is recreated after
failure; only the invalid trailing record of its closed event file is truncated,
so already valid records remain readable. The policy and optimizer continue updating in memory. An unrelated
process/node failure before another successful checkpoint still loses that
unsaved progress.

Controls:

- `GMT_STORAGE_RETRY_SECONDS=30`: per-process optional-write retry interval.
- `GMT_STORAGE_RETRY_ITERATIONS=5`: pending checkpoint retry interval.
- `GMT_STORAGE_RESERVE_GB=2`: free-space reserve in GiB. Checkpoint preflight also
  budgets the last complete checkpoint size (2 GiB before the first save).
  Preflight cannot guarantee space on a shared filesystem; actual write errors
  are caught and voted too. Quota exhaustion is handled even when statvfs reports
  free space.

Console and TensorBoard report `Storage/current_iteration`,
`Storage/last_saved_iteration` and `Storage/checkpoint_pending`. Storage recovery
triggers a save of the current state, not a replay of a stale captured state.
No checkpoint retention/deletion policy is enabled implicitly.
