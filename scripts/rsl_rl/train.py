# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys


def _gmt_apply_dist_physical_gpus() -> None:
    """多卡时按 rank 只暴露一张物理 GPU，避免 Isaac/Omniverse Vulkan 与 CUDA 枚举不一致。

    用法（8 卡机器上前 4 张已占用，只用 4–7 训 4 进程）::

        export GMT_DIST_PHYSICAL_GPUS=4,5,6,7
        torchrun --nproc_per_node=4 ... train.py --distributed ...

    须保证 ``len(GMT_DIST_PHYSICAL_GPUS 列表) == nproc_per_node``。
    """
    spec = os.environ.get("GMT_DIST_PHYSICAL_GPUS", "").strip()
    lr_s = os.environ.get("LOCAL_RANK")
    if not spec or lr_s is None:
        return
    ids = [x.strip() for x in spec.split(",") if x.strip()]
    if not ids:
        return
    lr = int(lr_s)
    if lr >= len(ids):
        raise RuntimeError(
            f"LOCAL_RANK={lr} 超出 GMT_DIST_PHYSICAL_GPUS 长度 ({len(ids)}): {ids}"
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = ids[lr]
    os.environ["GMT_DIST_ONE_VISIBLE_GPU"] = "1"
    print(f"[GMT] LOCAL_RANK={lr} → 仅可见物理 GPU {ids[lr]}（CUDA 内为 cuda:0）")


def _gmt_torch_local_rank() -> int:
    """与 torchrun 一致；单卡可见时 AppLauncher 可能未设置 local_rank。"""
    return int(os.environ.get("LOCAL_RANK", "0"))


from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# parser.add_argument("--registry_name", type=str, required=True, help="The name of the wand registry.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

_gmt_apply_dist_physical_gpus()

# AppLauncher 在 distributed=True 时会把 active_gpu / physics_gpu 设为 LOCAL_RANK。
# 每进程仅 1 张可见 GPU（GMT_DIST_ONE_VISIBLE_GPU）时 CUDA 只有 ordinal 0，必须用 0 否则会
# cudaErrorInvalidDevice → “CUDA in bad state” / PhysX 无法创建 context。
_gmt_single_visible = os.environ.get("GMT_DIST_ONE_VISIBLE_GPU") == "1" and getattr(
    args_cli, "distributed", False
)
_gmt_saved_app_distributed = False
if _gmt_single_visible:
    _gmt_saved_app_distributed = args_cli.distributed
    args_cli.distributed = False
    args_cli.device = "cuda:0"
    _ws = int(os.environ.get("WORLD_SIZE", "1"))
    if _ws > 1:
        _n = max((os.cpu_count() or 1) // _ws, 1)
        os.environ["PXR_WORK_THREAD_LIMIT"] = str(_n)
        os.environ["OPENBLAS_NUM_THREADS"] = str(_n)
        sys.argv.append(f"--/plugins/carb.tasking.plugin/threadCount={_n}")
    print("[GMT] AppLauncher: 单卡可见模式 → device=cuda:0，active_gpu/physics_gpu=0（非 LOCAL_RANK）")

# launch omniverse app
app_launcher = AppLauncher(args_cli)
if _gmt_single_visible:
    args_cli.distributed = _gmt_saved_app_distributed
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
from datetime import datetime



from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_pickle, dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from whole_body_tracking.rsl_rl.multi_critic_vecenv_wrapper import MultiCriticVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

def setup_sdpa_backend():
    # 全局禁用 Flash SDP 和内存优化 SDP，强制使用 math 实现
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def _gmt_torch_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _gmt_is_distributed_job() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _gmt_get_resume_checkpoint_path(log_root_path: str, load_run: str, checkpoint: str) -> str:
    """未指定具体 load_run 时，从最新 run 起向前找第一个含 checkpoint 的目录。"""
    import re

    if load_run not in (".*", ""):
        return get_checkpoint_path(log_root_path, load_run, checkpoint)

    runs = [
        os.path.join(log_root_path, entry.name)
        for entry in os.scandir(log_root_path)
        if entry.is_dir() and re.match(load_run, entry.name)
    ]
    if not runs:
        raise ValueError(f"No runs present in the directory: '{log_root_path}' match: '{load_run}'.")
    runs.sort()
    for run_path in reversed(runs):
        model_checkpoints = [f for f in os.listdir(run_path) if re.match(checkpoint, f)]
        if model_checkpoints:
            model_checkpoints.sort(key=lambda m: f"{m:0>15}")
            return os.path.join(run_path, model_checkpoints[-1])
    raise ValueError(
        f"No checkpoints in any run directory under '{log_root_path}' match '{checkpoint}'."
    )


def _gmt_make_synced_log_dir(log_root_path: str, run_name: str) -> str:
    """多卡时由 rank 0 生成 run 子目录名并广播，避免各进程各建一个日志文件夹。"""
    if not _gmt_is_distributed_job():
        subdir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if run_name:
            subdir += f"_{run_name}"
        return os.path.join(log_root_path, subdir)

    import torch.distributed as dist

    rank = _gmt_torch_rank()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    print(
        f"[GMT][rank={rank}] syncing log dir (world_size={world_size}, "
        f"dist_init={dist.is_initialized()})...",
        flush=True,
    )
    if not dist.is_initialized():
        # torchrun 已通过环境变量注入 RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT，用 env:// 最稳妥
        dist.init_process_group(backend="nccl", init_method="env://")
        local_rank = _gmt_torch_local_rank()
        if os.environ.get("GMT_DIST_ONE_VISIBLE_GPU") == "1":
            torch.cuda.set_device(0)
        else:
            torch.cuda.set_device(local_rank)
        print(f"[GMT][rank={rank}] process group initialized.", flush=True)

    payload = [None]
    if rank == 0:
        subdir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if run_name:
            subdir += f"_{run_name}"
        payload[0] = subdir
    dist.broadcast_object_list(payload, src=0)
    log_dir = os.path.join(log_root_path, payload[0])
    if rank == 0:
        os.makedirs(log_dir, exist_ok=True)
    dist.barrier()
    print(f"[GMT][rank={rank}] log dir ready: {log_dir}", flush=True)
    return log_dir

@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    setup_sdpa_backend()
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # Multi-process + CUDA_VISIBLE_DEVICES causes Isaac Sim "CUDA in bad state" and unresolved USD (no rigid bodies).
    # See: https://github.com/isaac-sim/IsaacLab/issues/2756
    # 若使用 GMT_DIST_PHYSICAL_GPUS，则为每 rank 故意只暴露一张卡，可忽略该警告。
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES")
        and os.environ.get("GMT_DIST_ONE_VISIBLE_GPU") != "1"
        and (os.environ.get("RANK") is not None or os.environ.get("LOCAL_RANK") is not None)
    ):
        print(
            "[WARNING] CUDA_VISIBLE_DEVICES is set while running with torch.distributed. "
            "This can cause 'CUDA being in bad state' and 'No contact sensors/rigid bodies' errors. "
            "Recommendation: remove CUDA_VISIBLE_DEVICES and use --distributed with torch.distributed.run, "
            "or use GMT_DIST_PHYSICAL_GPUS=4,5,6,7 for per-rank single-GPU isolation."
        )

    # multi-gpu training: each process uses its local rank as device; process-specific usd_dir for URDF conversion
    if getattr(args_cli, "distributed", False) and args_cli.distributed:
        lr = _gmt_torch_local_rank()
        if os.environ.get("GMT_DIST_ONE_VISIBLE_GPU") == "1":
            env_cfg.sim.device = "cuda:0"
            agent_cfg.device = "cuda:0"
        else:
            env_cfg.sim.device = f"cuda:{lr}"
            agent_cfg.device = f"cuda:{lr}"
        env_cfg.seed = agent_cfg.seed + lr
        agent_cfg.seed = env_cfg.seed
        if hasattr(env_cfg.scene, "robot") and hasattr(env_cfg.scene.robot, "spawn"):
            spawn = env_cfg.scene.robot.spawn
            if hasattr(spawn, "usd_dir") and spawn.usd_dir is None:
                spawn.usd_dir = f"/tmp/IsaacLab/gmt_rank{lr}"
            
    # # load the motion file from the wandb registry
    # registry_name = args_cli.registry_name
    # if ":" not in registry_name:  # Check if the registry name includes alias, if not, append ":latest"
    #     registry_name += ":latest"
    # import pathlib

    # import wandb

    # api = wandb.Api()
    # artifact = api.artifact(registry_name)
    # env_cfg.commands.motion.motion_file = str(pathlib.Path(artifact.download()) / "motion.npz")
    registry_name = None
    env_cfg.commands.motion.motion_file = args_cli.motion_file

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # resume 须在创建本次 run 目录之前解析，否则新空目录会被 load_run=.* 当成最新 run
    resume_path = None
    if agent_cfg.resume:
        resume_path = _gmt_get_resume_checkpoint_path(
            log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint
        )
        print(f"[INFO]: Resume checkpoint: {resume_path}", flush=True)
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = _gmt_make_synced_log_dir(log_root_path, agent_cfg.run_name or "")
    print(f"[INFO] Run log directory: {log_dir}", flush=True)

    # create isaac environment
    print(f"[GMT][rank={_gmt_torch_rank()}] creating Isaac env (num_envs={env_cfg.scene.num_envs})...", flush=True)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl（与 IsaacLab 一致：runner 的 clip_actions 在此生效）
    clip_actions = getattr(agent_cfg, "clip_actions", None)
    if getattr(agent_cfg.algorithm, "class_name", "PPO") == "MultiCriticPPO":
        env = MultiCriticVecEnvWrapper(
            env,
            reward_groups=agent_cfg.algorithm.reward_groups,
            group_weights=agent_cfg.algorithm.group_weights,
            clip_actions=clip_actions,
        )
    else:
        env = RslRlVecEnvWrapper(env, clip_actions=clip_actions)

    # create runner from rsl-rl
    runner = OnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device, registry_name=registry_name
    )
    # write git state to logs
    if _gmt_torch_rank() == 0:
        runner.add_git_repo_to_log(__file__)
    if resume_path is not None:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)
    else:
        runner.maybe_load_external_command_encoder()

    # dump the configuration into log-directory（仅 rank 0 写盘，避免多进程重复建目录/写文件）
    if _gmt_torch_rank() == 0:
        os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
        dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
