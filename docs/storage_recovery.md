# Disk-full recovery for distributed PPO

The current v1 launcher reads `config/a3u/training.yaml`. Its `data` field
contains the public index and weights; `init_checkpoint`, `resume_run`,
`checkpoint` and `auto_resume` define startup. See the
[test03 command](sonic_v1_dlc.md#test03从已有权重初始化新实验) and
[experiment configuration](../config/a3u/README.md).

A new experiment, including weights-only initialization, gets a Beijing
`YYYY-MM-DD_HH-MM-SS_<run_name>` directory. With `auto_resume: true`, a DLC job
binds that actual directory to its stable job ID in
`<log_root>/<experiment>/_launches/<job-id>.json`. The binding is locked and
published atomically. A restart of the same job restores its latest complete
checkpoint; a different job with the same run_name creates a different run.
Local launches without a stable job ID do not guess which prior run to resume.
Use explicit `resume_run` or a deliberate `GMT_LAUNCH_ID`.

For full resume, set `init_checkpoint: null`, set `resume_run` to an existing
actual run directory name, and use `checkpoint: latest` or `model_N`. Resume
continues in that directory. Selecting an older point than a newer complete
checkpoint in the same run is rejected. Do not run two active jobs against the
same run. `max_iterations` in this YAML workflow is the total target, default
100000; restarting does not extend it. v1 model_26500 resumes at update 26501.
Older pooled checkpoints require [offline v2 conversion](checkpoint_v2.md).

The old fixed `GMT_AUTO_RESUME_RUN` workflow used by historical test02 is not
the current entry point. Remove that variable, along with old `GMT_DATA_CONFIG`,
`GMT_MOTION_INDEX` and `GMT_SAMPLING_CONFIG`; use `GMT_TRAINING_CONFIG` to select
another experiment YAML. Resource selection remains 4 DLC nodes with 8 GPUs
each. Deploy the intended code before launching; editing the local tree does
not change running training.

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

For a new experiment initialized from a parent policy, set `init_checkpoint`
and leave `resume_run: null`. It inherits model weights and normalizers, with
fresh optimizers, sampling and iteration 0. Restarts before the first successful
save may repeat initialization in the same bound run only if the parent SHA
still matches. Once a child checkpoint exists, recovery no longer needs the
parent file. If all child checkpoints are invalid, the binding is malformed,
or its run directory is missing, startup fails instead of silently restarting.
A new launch cannot proceed if it cannot durably publish its recovery binding;
this is a startup safety requirement, distinct from optional logging failure
while training is already running.
