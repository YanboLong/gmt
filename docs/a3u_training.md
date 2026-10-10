# A3U Sonic training

`Tracking-Flat-A3U-Sonic-v0` uses the MIRAX Sonic network/PPO settings with the A3U
robot and Newton MJWarp physics. The policy controls 29 body joints. The 2 head
and 32 finger joints are fixed at zero during conversion; the original URDF and
reference NPZ are retained unchanged. This configuration is a simulation training
baseline, not an actuator calibration for hardware deployment.

## Tested environment

Use the existing `gmt_next` conda environment, Python 3.12, and CUDA GPU access.
The original `IsaacLab3` checkout predates GMT's launcher and articulation ordering
APIs. The environment therefore uses a separate editable Isaac Lab checkout at
`$CONDA_PREFIX/src/IsaacLab-gmt`, fixed to official commit
`8fbdc3852b3f452f84852b1c4f0035a471d4baa6`.

The tested physics stack is Isaac Sim `6.0.0.1`, Newton `1.5.2`, MuJoCo and
MuJoCo Warp `3.11.0`, Warp `1.16.0`, Newton USD schemas `0.4.1`, USD Exchange
`2.3.0`, PyTorch `2.11.0+cu128`, and RSL-RL `5.4.1`. The framework checkout
supports overriding Isaac Sim's older Newton/MuJoCo package pins. `pip check`
therefore reports those metadata conflicts; actual Newton training and PhysX
playback must be tested, rather than interpreting a successful install as proof
of runtime compatibility. The complete installed package snapshot is saved with
the acceptance logs.

Do not run `uv sync` against the repository's default external source paths to
reproduce this conda setup: they refer to a different local Isaac Lab location.

## Convert and validate

After accepting NVIDIA's Omniverse EULA:

```bash
conda activate gmt_next
export OMNI_KIT_ACCEPT_EULA=YES
python scripts/convert_urdf_to_usd.py --robot a3u
python scripts/validate_a3u_asset.py
python -m unittest discover -s tests -v
```

The output is `source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/usd/a3u_29dof.usd`.
It has a floating base, zero USD drive gains, 29 active joints, and no external
asset dependencies. Nested instances are expanded, fixed joints merged, and
collision cylinders converted to capsules. Actuator gains come from the MIRAX
body-part baseline; effort and velocity limits come from the A3U URDF.

The supplied motion has 634 frames at 50 Hz. The loader uses its `joint_names`
and `body_names` to map arrays independently, and honors `quaternion_order=wxyz`.
The simulator uses xyzw internally. Both `quat_order` and `quaternion_order` are
supported, with conflicting values rejected. Unnamed legacy files retain their
index-based mapping and quaternion heuristic.

## Train

```bash
GMT_VALIDATE_FINITE=1 python scripts/rsl_rl/train.py \
  --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 4096 --max_iterations 50 \
  --logger tensorboard --run_name a3u_4096x50 --viz none
```

The default is Newton MJWarp, with a 0.005 s physics step, two solver substeps,
and policy decimation 4 (50 Hz). Each PPO iteration collects 24 steps per
environment, or 98,304 environment steps, then performs 5 learning epochs with
4 minibatches. The run starts from scratch unless explicitly resumed.

`GMT_VALIDATE_FINITE=1` checks raw observations, rewards, actions, losses and
policy parameters, before observation sanitization can conceal invalid values.
The run writes the resolved configuration, joint/body layout, TensorBoard data,
checkpoint, `iteration_timings.csv`, `startup_timing.json`, and
`training_completion.json` under `logs/rsl_rl/A3U_flat_sonic/`.

```bash
python scripts/summarize_training_timing.py logs/rsl_rl/A3U_flat_sonic/RUN_DIRECTORY
```

Timings synchronize CUDA at phase boundaries. `compute_s` includes rollout and
PPO update; `wall_s` additionally includes iteration logging, validation and
in-loop checkpoint work. Initialization is reported separately. The summary
includes all iterations and a steady-state summary excluding the first 5.
Final checkpoint/export work is included in `learn_wall_s`, outside the per-round
CSV. First-use kernel compilation may make a fresh cache slower than subsequent
runs. Report whether kernels were already cached.

## Play with Isaac Sim PhysX

```bash
python scripts/rsl_rl/play.py \
  --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 1 --load_run RUN_DIRECTORY --checkpoint model_49.pt \
  --max_steps 1000 --skip_export --viz kit \
  --video --video_length 1000 \
  physics=isaacsim_physx renderer=isaacsim_rtx
```

`RUN_DIRECTORY` is the timestamped directory name, not its full path. The final
checkpoint is `model_49.pt` because iterations are zero-indexed. Omit `--max_steps`
and the video flags for continuous interactive playback. `--skip_export` skips
optional ONNX export, not policy loading or inference. Playback compares the
explicit joint/body ordering and action dimension against `robot_layout.json`, failing
explicitly on mismatch. Training-time pushes are disabled by play mode. The Kit camera follows the robot,
so motion resampling along this 17 m trajectory does not move it out of view.

A 50-iteration checkpoint may fall and reset frequently. Acceptance checks the
runtime pipeline and numerical validity; it does not claim motion convergence.

## Cold compilation profiling

To measure first-use Warp module compilation separately without clearing the
normal cache, choose an empty directory and wrap the same training command:

```bash
WARP_CACHE_PATH="$PWD/logs/a3u_cold_cache_new" GMT_VALIDATE_FINITE=1 \
  python scripts/profile_warp_compile.py --output logs/a3u_compile.json -- \
  scripts/rsl_rl/train.py --task Tracking-Flat-A3U-Sonic-v0 \
  --motion_file example/a3/CGC_Sideways_Posture_00122.npz \
  --num_envs 4096 --max_iterations 50 --logger tensorboard \
  --run_name a3u_cold --viz none
```

The profiler is specific to the tested Warp 1.16 API. It records code generation
and module build wall time only when a new module is compiled; cache lookups are
excluded. This time is part of startup and possibly initial iterations, not an
extra duration to add to the overall process wall time.
