# BeyondMimic Motion Tracking Code

[![IsaacSim](https://img.shields.io/badge/IsaacSim-6.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/20.04/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/license/mit)

[[Website]](https://beyondmimic.github.io/)
[[Arxiv]](https://arxiv.org/abs/2508.08241)
[[Video]](https://youtu.be/RS_MtKVIAzY)

## Overview

GMT 的训练、部署、数据处理及实验报告统一收录在 [docs 文档目录](docs/README.md)。
A3U 实验统一配置在 [config/a3u/training.yaml](config/a3u/training.yaml)：数据范围与权重位于 `data`，训练规模、日志、初始化和续训也由同一文件描述。

```bash
python scripts/train.py --config config/a3u/training.yaml --print-config
python scripts/train.py --config config/a3u/training.yaml
```

默认配置为 test03：从 79000 权重初始化新实验；本地使用前请改成可访问的数据、模型和日志路径。
首次启动自动添加北京时间，DLC 同一任务重启恢复自己的 run；完整说明见 [实验配置](config/a3u/README.md) 和 [DLC 启动](docs/sonic_v1_dlc.md)。

BeyondMimic is a versatile humanoid control framework that provides highly dynamic motion tracking with the
state-of-the-art motion quality on real-world deployment and steerable test-time control with guided diffusion-based
controllers.

This repo covers the motion tracking training in BeyondMimic. **You should be able to
train any sim-to-real-ready motion in the LAFAN1 dataset, without tuning any parameters**.

For sim-to-sim and sim-to-real deployment, please refer to
the [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller).

## Installation

This project targets **Isaac Lab 3.0** (Python 3.12). The root `pyproject.toml` binds a local Isaac Lab checkout through `[tool.uv.sources]` (default relative path `../../omni/IsaacLab`).

```bash
cd whole_body_tracking
uv sync --extra isaacsim
```

Or attach it to an existing Isaac Lab 3.0 environment:

```bash
cd /path/to/IsaacLab
uv pip install -e /path/to/whole_body_tracking --no-deps
```

Launch scripts with `uv run --extra isaacsim python ...`. Default physics/renderer are Newton (`physics=newton_mjwarp renderer=newton_renderer`); switch PhysX with `physics=isaacsim_physx renderer=isaacsim_rtx`. Visualization uses `--viz` (`none`, `newton_gl`, `viser`, `kit`, …).

Training checkpoint saves also export the current ONNX policies to RK3588 RKNN,
keeping one latest file per model role. Install the isolated CPU converter once
from the GMT root (Linux x86_64, Python 3.12):

```bash
python tools/setup_rknn.py
```

Continue using the existing training environment and commands. Local checkouts use
`.venv-rknn/`; DSW deployments automatically use the persistent Conda environment
`/mnt/workspace/yanbo/miniconda3/envs/rknn`, independent of the training packages.
Create that Conda environment once on 580 before running the setup script there.
See [RKNN export](docs/rknn_export.md) for output paths, validation and failure handling.

- Pull the robot description files from GCS if you do not already have them:

```bash
cd whole_body_tracking
curl -L -o unitree_description.tar.gz https://storage.googleapis.com/qiayuanl_robot_descriptions/unitree_description.tar.gz && \
tar -xzf unitree_description.tar.gz -C source/whole_body_tracking/whole_body_tracking/assets/ && \
rm unitree_description.tar.gz
```

DSW 580 的私有运行副本、同步和 CPFS 续训见 [DSW 部署说明](docs/dsw_private_runtime.md)。

## Motion Tracking

### Motion Preprocessing & Registry Setup

In order to manage the large set of motions we used in this work, we leverage the WandB registry to store and load
reference motions automatically.
Note: The reference motion should be retargeted and use generalized coordinates only.

- Gather the reference motion datasets (please follow the original licenses), we use the same convention as .csv of
  Unitree's dataset

    - Unitree-retargeted LAFAN1 Dataset is available
      on [HuggingFace](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
    - Sidekicks are from [KungfuBot](https://kungfu-bot.github.io/)
    - Christiano Ronaldo celebration is from [ASAP](https://github.com/LeCAR-Lab/ASAP).
    - Balance motions are from [HuB](https://hub-robot.github.io/)


- Log in to your WandB account; access Registry under Core on the left. Create a new registry collection with the name "
  Motions" and artifact type "All Types".


- Convert retargeted motions to include the maximum coordinates information (body pose, body velocity, and body
  acceleration) via forward kinematics,

```bash
uv run --extra isaacsim python scripts/csv_to_npz.py --input_file {motion_name}.csv --input_fps 30 --viz none
```

Converted motion npz files store body quaternions in Isaac Lab 3.0 **xyzw** order (`quat_order=xyzw`). Legacy 2.x dumps without that field are converted on load.

- Test the converted motion by replaying it in Isaac Sim:

```bash
uv run --extra isaacsim python scripts/replay_npz.py --motion_file={motion_name}.npz
```

- Debugging
    - Make sure to export WANDB_ENTITY to your organization name, not your personal username.

### Policy Training

- Train policy by the following command:

```bash
uv run --extra isaacsim python scripts/train.py --task=Tracking-Flat-G1-v0 \
  --motion_file {motion_name}.npz --viz none \
  --logger wandb --log_project_name {project_name} --run_name {run_name}
```

Config-only smoke (no simulation launch):

```bash
uv run --extra isaacsim python scripts/smoke_env.py --task=Tracking-Flat-G1-v0 \
  --motion_file {motion_name}.npz --num_envs=16 --viz none
```

### Policy Evaluation

- Play the trained policy by the following command:

```bash
uv run --extra isaacsim python scripts/rsl_rl/play.py --task=Tracking-Flat-G1-v0 --num_envs=2 \
  --wandb_path={wandb-run-path} --viz newton_gl
```

The WandB run path can be located in the run overview. It follows the format {your_organization}/{project_name}/ along
with a unique 8-character identifier. Note that run_name is different from run_path.

## Code Structure

Below is an overview of the code structure for this repository:

- **`source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp`**
  This directory contains the atomic functions to define the MDP for BeyondMimic. Below is a breakdown of the functions:

    - **`commands.py`**
      Command library to compute relevant variables from the reference motion, current robot state, and error
      computations. This includes pose and velocity error calculation, initial state randomization, and adaptive
      sampling.

    - **`rewards.py`**
      Implements the DeepMimic reward functions and smoothing terms.

    - **`events.py`**
      Implements domain randomization terms.

    - **`observations.py`**
      Implements observation terms for motion tracking and data collection.

    - **`terminations.py`**
      Implements early terminations and timeouts.

- **`source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py`**
  Contains the environment (MDP) hyperparameters configuration for the tracking task.

- **`source/whole_body_tracking/whole_body_tracking/tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py`**
  Contains the PPO hyperparameters for the tracking task.

- **`source/whole_body_tracking/whole_body_tracking/robots`**
  Contains robot-specific settings, including armature parameters, joint stiffness/damping calculation, and action scale
  calculation.

- **`scripts`**
  Includes utility scripts for preprocessing motion data, training policies, and evaluating trained policies.

This structure is designed to ensure modularity and ease of navigation for developers expanding the project.

## A3U Sonic

See [A3U training and PhysX playback](docs/a3u_training.md) for the tested conda environment, 29-DOF USD conversion, training commands, and timing methodology.

The [A3U acceptance report](docs/a3u_acceptance.md) records 4096-environment training timings and Isaac Sim PhysX playback verification.

## A3U SuperMimic

`Tracking-Flat-A3U-SuperMimic-v0` adds an independent model-based tracker using a learned
world model and differentiable policy rollouts. See [the A3U SuperMimic implementation notes](docs/a3u_supermimic.md)
for the paper analysis, compact FK model, warmup, CPU-only checks, and train/play/evaluation commands.
See [code layers and task parameters](docs/supermimic_layout.md) for shared MDP configuration and checkpoint compatibility.
Use the shared training entrypoint to select the algorithm by task:

```bash
python scripts/train.py --task Tracking-Flat-A3U-SuperMimic-v0
```

This task defaults to the bundled A3U example motion. Use `--motion_file data/bones-seed`
to select a dataset, or add `--check --num_envs 2` to validate configuration without training.
SONIC/PPO tasks also use `scripts/train.py --task ...`; all tasks share the existing training launcher.
SuperMimic writes TensorBoard events directly to `logs/rsl_rl/a3u_flat_supermimic/<timestamp>/`.
`Train/mean_reward` is the mean completed-episode return; `Train/mean_step_reward` is logged separately.
Use the standard `--logger tensorboard`, `--run_name`, and resume options; no log-conversion process is needed.
The existing A3U Sonic task keeps its current configuration.
