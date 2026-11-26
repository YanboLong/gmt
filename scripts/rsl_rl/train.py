# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common GMT training entrypoint for PPO and SuperMimic tasks."""

"""Resolve env cfg first, then launch Isaac Sim via launch_simulation."""

import argparse
import json
import time

_PROCESS_START = time.perf_counter()
import os
import sys
from pathlib import Path

if "--check" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_training_lease = _bootstrap.acquire_training_lease()
_bootstrap.setup()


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
        raise RuntimeError(f"LOCAL_RANK={lr} 超出 GMT_DIST_PHYSICAL_GPUS 长度 ({len(ids)}): {ids}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ids[lr]
    os.environ["GMT_DIST_ONE_VISIBLE_GPU"] = "1"
    print(f"[GMT] LOCAL_RANK={lr} → 仅可见物理 GPU {ids[lr]}（CUDA 内为 cuda:0）")


def _gmt_torch_local_rank() -> int:
    """与 torchrun 一致；单卡可见时 launcher 可能未设置 local_rank。"""
    return int(os.environ.get("LOCAL_RANK", "0"))


if "--check" not in sys.argv:
    from isaaclab.app import add_launcher_args

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train a registered GMT task.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--check", action="store_true", help="Validate SuperMimic configuration without simulation.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append Isaac Lab 3.0 launcher args
if "--check" in sys.argv:
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--viz", nargs="+", default=["none"])
else:
    add_launcher_args(parser)
_bootstrap.add_legacy_headless_arg(parser)
# --viz accepts multiple values; keep trailing Hydra overrides out of that list.
_overrides = [
    token
    for token in sys.argv[1:]
    if "=" in token and token.startswith(("agent.", "env.", "physics=", "renderer=", "presets="))
]
args_cli, hydra_args = parser.parse_known_args([token for token in sys.argv[1:] if token not in _overrides])
hydra_args += _overrides

if int(os.environ.get("WORLD_SIZE", "1")) > 1:
    if "LOCAL_RANK" not in os.environ or "RANK" not in os.environ:
        parser.error("Multi-node jobs must use torchrun (on DLC, use scripts/train_dlc.py)")
    args_cli.distributed = True

if args_cli.check:
    import gymnasium as gym
    import whole_body_tracking.tasks  # noqa: F401
    from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets

    if "supermimic_cfg_entry_point" not in gym.spec(args_cli.task).kwargs:
        parser.error("--check is currently supported only for SuperMimic tasks")
    env_cfg, agent_cfg = resolve_env_cfg_with_presets(
        args_cli.task, hydra_args, agent_cfg_entry_point="supermimic_cfg_entry_point"
    )
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.motion_file is not None:
        env_cfg.commands.motion.motion_file = args_cli.motion_file
    motion_path = Path(env_cfg.commands.motion.motion_file).resolve()
    if not motion_path.exists():
        raise FileNotFoundError(motion_path)
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = agent_cfg.seed
    agent_cfg.device = args_cli.device
    agent_cfg.validate()
    if hasattr(env_cfg, "configure_depth_camera"):
        env_cfg.configure_depth_camera()
    env_cfg.validate()
    print(
        json.dumps(
            {
                "task": args_cli.task,
                "entry_point": gym.spec(args_cli.task).entry_point,
                "num_envs": env_cfg.scene.num_envs,
                "motion_file": str(motion_path),
                "physics": type(env_cfg.sim.physics).__name__,
                "agent": agent_cfg.to_dict(),
                "simulation_launched": False,
            },
            indent=2,
        )
    )
    raise SystemExit(0)

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

_gmt_apply_dist_physical_gpus()

# launch_simulation / AppLauncher 在 distributed=True 时会把 active_gpu / physics_gpu 设为 LOCAL_RANK。
# 每进程仅 1 张可见 GPU（GMT_DIST_ONE_VISIBLE_GPU）时 CUDA 只有 ordinal 0，必须用 0 否则会
# cudaErrorInvalidDevice → “CUDA in bad state” / PhysX 无法创建 context。
_gmt_single_visible = os.environ.get("GMT_DIST_ONE_VISIBLE_GPU") == "1" and getattr(args_cli, "distributed", False)
_gmt_saved_app_distributed = False
if _gmt_single_visible:
    _gmt_saved_app_distributed = args_cli.distributed
    args_cli.distributed = False
    args_cli.device = "cuda:0"
    _ws = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if _ws > 1:
        _n = max((os.cpu_count() or 1) // _ws, 1)
        os.environ["PXR_WORK_THREAD_LIMIT"] = str(_n)
        os.environ["OPENBLAS_NUM_THREADS"] = str(_n)
        sys.argv.append(f"--/plugins/carb.tasking.plugin/threadCount={_n}")
    print("[GMT] launcher: 单卡可见模式 → device=cuda:0，active_gpu/physics_gpu=0（非 LOCAL_RANK）")

"""Rest everything follows."""

_bootstrap.ensure_urdf_physx_schemas_if_kitless(args_cli)

from datetime import datetime

import gymnasium as gym
import torch

# Import extensions to set up environment tasks.
# Do not import DirectMARLEnv / ManagerBasedRLEnv / exporters here: they load pxr
# before SimulationApp and break --viz kit.
import whole_body_tracking.tasks  # noqa: F401
from isaaclab.app import launch_simulation
from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab_rl.entrypoints.common import apply_video_recording, dump_train_configs, pre_launch_video_config
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from whole_body_tracking.utils.checkpoint_paths import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

_supermimic = "supermimic_cfg_entry_point" in gym.spec(args_cli.task).kwargs
_agent_entry_point = "supermimic_cfg_entry_point" if _supermimic else "rsl_rl_cfg_entry_point"
if _supermimic and (args_cli.distributed or int(os.environ.get("WORLD_SIZE", "1")) != 1):
    parser.error("SuperMimic currently supports single-process training")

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
    """Resolve both checkpoint directories and historical flat files."""
    return get_checkpoint_path(log_root_path, load_run, checkpoint)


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
        f"[GMT][rank={rank}] syncing log dir (world_size={world_size}, dist_init={dist.is_initialized()})...",
        flush=True,
    )
    if not dist.is_initialized():
        from whole_body_tracking.utils.distributed import initialize_distributed

        initialize_distributed(args_cli.device)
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
        from whole_body_tracking.utils.storage_safety import storage_guard
        storage_guard(log_dir).run("run directory", lambda: os.makedirs(log_dir, exist_ok=True))
    dist.barrier()
    print(f"[GMT][rank={rank}] log dir ready: {log_dir}", flush=True)
    return log_dir


@hydra_task_config(args_cli.task, _agent_entry_point)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    setup_sdpa_backend()
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if _supermimic and getattr(agent_cfg, "logger", None) == "swanlab":
        raise ValueError("SwanLab is supported by the Sonic/RSL-RL runner, not the independent SuperMimic trainer.")
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    args_cli.device = env_cfg.sim.device

    if not _supermimic:
        try:
            from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

            agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, "5.0.1")
        except Exception:
            pass

    print(f"[INFO]: Physics backend cfg: {type(env_cfg.sim.physics).__name__}")
    print(f"[INFO]: Renderer cfg: {type(getattr(env_cfg, 'renderer', None)).__name__}")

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
    if getattr(args_cli, "distributed", False) or _gmt_saved_app_distributed:
        lr = _gmt_torch_local_rank()
        if os.environ.get("GMT_DIST_ONE_VISIBLE_GPU") == "1":
            env_cfg.sim.device = "cuda:0"
            agent_cfg.device = "cuda:0"
            args_cli.device = "cuda:0"
        else:
            env_cfg.sim.device = f"cuda:{lr}"
            agent_cfg.device = f"cuda:{lr}"
            args_cli.device = env_cfg.sim.device
        # LOCAL_RANK repeats on every node. Use global RANK for independent
        # environment randomization; the motion pool keeps a separate shared seed.
        env_cfg.seed = agent_cfg.seed + _gmt_torch_rank()
        agent_cfg.seed = env_cfg.seed
        if hasattr(env_cfg.scene, "robot") and hasattr(env_cfg.scene.robot, "spawn"):
            spawn = env_cfg.scene.robot.spawn
            if hasattr(spawn, "usd_dir") and spawn.usd_dir is None:
                spawn.usd_dir = f"/tmp/IsaacLab/gmt_rank{_gmt_torch_rank()}"

    registry_name = None
    if args_cli.motion_file is not None:
        env_cfg.commands.motion.motion_file = args_cli.motion_file

    if not _supermimic:
        from whole_body_tracking.rsl_rl.utils.performance import prune_clean_command_observation

        if prune_clean_command_observation(env_cfg, agent_cfg.algorithm.to_dict()):
            print("[PPO] Unused duplicate clean-command observation disabled.", flush=True)

    if _supermimic:
        agent_cfg.device = env_cfg.sim.device
        agent_cfg.validate()
        if hasattr(env_cfg, "configure_depth_camera"):
            env_cfg.configure_depth_camera()
        env_cfg.actions.joint_pos.noise_std = agent_cfg.action_noise
        motion_path = Path(env_cfg.commands.motion.motion_file)
        if not motion_path.exists():
            raise FileNotFoundError(f"Motion file/directory does not exist: {motion_path}")
        env_cfg.commands.motion.motion_file = str(motion_path.resolve())

    # specify directory for logging experiments
    log_root_path = str(_bootstrap.training_log_root(agent_cfg.experiment_name))
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # resume 须在创建本次 run 目录之前解析，否则新空目录会被 load_run=.* 当成最新 run
    resume_path = None
    from whole_body_tracking.utils.distributed import initialize_distributed, rank_zero_call

    initialize_distributed(env_cfg.sim.device)
    from whole_body_tracking.utils.storage_safety import storage_guard
    auto_resume = os.environ.get("GMT_AUTO_RESUME", "0") == "1"
    experiment = json.loads(os.environ["GMT_EXPERIMENT_CONFIG_JSON"]) if os.environ.get("GMT_EXPERIMENT_CONFIG_JSON") else None
    initial_checkpoint = getattr(agent_cfg, "init_checkpoint", None)
    if initial_checkpoint:
        if _supermimic or agent_cfg.resume:
            raise ValueError("--init_checkpoint supports fresh RSL-RL experiments; do not combine it with --resume")
        if getattr(agent_cfg.policy, "command_encoder_checkpoint_path", ""):
            raise ValueError("--init_checkpoint cannot be combined with a separate command encoder checkpoint")
    if experiment is not None:
        from whole_body_tracking.utils.distributed import require_same
        from whole_body_tracking.utils.experiment_run import dlc_launch_id, resolve_experiment_run

        require_same(experiment, "experiment configuration")
        resume_path, log_dir = rank_zero_call(lambda: resolve_experiment_run(
            log_root_path, agent_cfg.run_name, int(os.environ.get("WORLD_SIZE", "1")),
            initial_checkpoint=initial_checkpoint,
            resume_run=agent_cfg.load_run if agent_cfg.resume else None,
            checkpoint=agent_cfg.load_checkpoint if agent_cfg.resume else "latest",
            auto_resume=auto_resume, launch_id=dlc_launch_id()))
        print(f"[Experiment] {'resume=' + resume_path if resume_path else 'new experiment at iteration 0'}; "
              f"run={log_dir}", flush=True)
    elif auto_resume:
        from whole_body_tracking.utils.checkpoint_transaction import resolve_auto_resume
        resume_path, log_dir = rank_zero_call(lambda: resolve_auto_resume(
            log_root_path, os.environ.get("GMT_AUTO_RESUME_RUN", ""),
            os.environ.get("GMT_RESUME_RUN", ""), os.environ.get("GMT_CHECKPOINT", ""),
            int(os.environ.get("WORLD_SIZE", "1")), initial_checkpoint=initial_checkpoint))
        rank_zero_call(lambda: storage_guard(log_dir).run("run directory", lambda: Path(log_dir).mkdir(
            parents=True, exist_ok=True)))
        print(f"[Resume] {'automatic recovery: ' + resume_path if resume_path else 'new weights initialization'}; "
              f"stable run: {log_dir}", flush=True)
    elif agent_cfg.resume:
        resume_path = rank_zero_call(
            lambda: _gmt_get_resume_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        )
        print(f"[INFO]: Resume checkpoint: {resume_path}", flush=True)
    elif initial_checkpoint:
        from whole_body_tracking.utils.checkpoint_initialization import inspect_initial_checkpoint
        rank_zero_call(lambda: inspect_initial_checkpoint(initial_checkpoint))
    # specify directory for logging runs: {time-stamp}_{run_name}
    if experiment is None and not auto_resume:
        log_dir = _gmt_make_synced_log_dir(log_root_path, agent_cfg.run_name or "")
    print(f"[INFO] Run log directory: {log_dir}", flush=True)

    pre_launch_video_config(env_cfg, args_cli=args_cli)
    env_cfg.log_dir = log_dir
    apply_video_recording(env_cfg, log_dir, args_cli)

    with launch_simulation(env_cfg, args_cli):
        if _gmt_single_visible:
            args_cli.distributed = _gmt_saved_app_distributed

        # create isaac environment
        print(
            f"[GMT][rank={_gmt_torch_rank()}] creating Isaac env (num_envs={env_cfg.scene.num_envs})...",
            flush=True,
        )
        _bootstrap.ensure_urdf_physx_schemas()
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
        from whole_body_tracking.utils.robot_layout import record_robot_layout

        if _gmt_torch_rank() == 0:
            storage_guard(log_dir).run("robot layout", lambda: record_robot_layout(env.unwrapped, log_dir, playback=False))
            if getattr(getattr(env_cfg, "actions", None), "joint_pos", None) is not None:
                action = env.unwrapped.action_manager.get_term("joint_pos")
                robot = env.unwrapped.scene[action.cfg.asset_name]
                gains = {}
                for actuator in robot.actuators.values():
                    kp = actuator.stiffness[0].detach().cpu().tolist()
                    kd = actuator.damping[0].detach().cpu().tolist()
                    gains.update(zip(actuator.joint_names, zip(kp, kd)))
                scales = (
                    action._scale[0].detach().cpu().tolist()
                    if isinstance(action._scale, torch.Tensor)
                    else [action._scale] * action.action_dim
                )
                print(
                    "[GMT] joint_pos gains and action_scale (initialized env 0; scale in rad per unit action):",
                    flush=True,
                )
                for joint_name, scale in zip(action._joint_names, scales):
                    kp, kd = gains[joint_name]
                    print(
                        f"  {joint_name:<32} Kp={kp:10.4f}  Kd={kd:8.4f}  action_scale={scale:.8f}",
                        flush=True,
                    )

        if _supermimic:
            from whole_body_tracking.supermimic.protocol import GMT_TASKS
            from whole_body_tracking.supermimic.runner import SuperMimicRunner

            runner_cls = SuperMimicRunner
            if args_cli.task == "Tracking-Terrain-A3U-SuperMimic-v0":
                from whole_body_tracking.supermimic.depth_runner import DepthSuperMimicRunner

                runner_cls = DepthSuperMimicRunner
            if args_cli.task in GMT_TASKS:
                from whole_body_tracking.supermimic.gmt_runner import GmtDepthSuperMimicRunner, GmtSuperMimicRunner

                runner_cls = GmtDepthSuperMimicRunner if "-Terrain-" in args_cli.task else GmtSuperMimicRunner
            runner = runner_cls(env.unwrapped, agent_cfg, log_dir)
        else:
            from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
            from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner

            if isinstance(env.unwrapped, DirectMARLEnv):
                env = multi_agent_to_single_agent(env)
            clip_actions = getattr(agent_cfg, "clip_actions", None)
            env = RslRlVecEnvWrapper(env, clip_actions=clip_actions)

            runner = OnPolicyRunner(
                env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device, registry_name=registry_name
            )
        # write git state to logs
        if _gmt_torch_rank() == 0:
            runner.add_git_repo_to_log(__file__)
        if resume_path is not None:
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")
            runner.load(resume_path)
        elif initial_checkpoint:
            from whole_body_tracking.utils.distributed import all_rank_call, require_same
            from whole_body_tracking.utils.checkpoint_initialization import write_initialization_receipt
            initialization = all_rank_call(lambda: runner.initialize_from_checkpoint(initial_checkpoint))
            require_same(initialization["sha256"], "initialization checkpoint")
            rank_zero_call(lambda: storage_guard(log_dir).run(
                "initialization receipt", lambda: write_initialization_receipt(log_dir, initialization)))
        elif not _supermimic:
            runner.maybe_load_external_command_encoder()

        # dump the configuration into log-directory（仅 rank 0 写盘，避免多进程重复建目录/写文件）
        if _gmt_torch_rank() == 0:
            storage_guard(log_dir).run("training config", lambda: dump_train_configs(log_dir, env_cfg, agent_cfg))
        if experiment is not None:
            def write_experiment_config():
                from whole_body_tracking.utils.checkpoint_transaction import write_json
                directory = Path(log_dir, "params")
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "experiment.json", dict(
                    experiment, actual_run=Path(log_dir).name, resume_checkpoint=resume_path,
                    effective_num_envs=env_cfg.scene.num_envs, effective_max_iterations=agent_cfg.max_iterations))
            rank_zero_call(lambda: storage_guard(log_dir).run("experiment config", write_experiment_config))

        # Keep initialization/JIT startup separate from synchronized iteration timing.
        training_start = time.perf_counter()
        if _gmt_torch_rank() == 0:
            def write_startup_timing():
                Path(log_dir, "startup_timing.json").write_text(
                    json.dumps(
                        {
                            "startup_s": training_start - _PROCESS_START,
                            "physics": type(env_cfg.sim.physics).__name__,
                            "num_envs": env_cfg.scene.num_envs,
                            "steps_per_env": agent_cfg.collection_steps(0) if _supermimic else agent_cfg.num_steps_per_env,
                        },
                        indent=2,
                    )
                )
            storage_guard(log_dir).run("startup_timing.json", write_startup_timing)
        # run training
        try:
            if _supermimic:
                runner.learn()
            else:
                runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
            training_finished = time.perf_counter()
        finally:
            try:
                if not _supermimic and getattr(runner, "logger_type", None) == "swanlab" and runner.writer is not None:
                    runner.writer.close()
            finally:
                env.close()

        if _gmt_torch_rank() == 0:
            def write_training_completion():
                Path(log_dir, "training_completion.json").write_text(
                    json.dumps(
                        {
                            "completed_iterations": agent_cfg.max_iterations,
                            "learn_wall_s": training_finished - training_start,
                            "process_wall_s_before_close": training_finished - _PROCESS_START,
                            "cuda_max_memory_allocated_bytes": (
                                torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
                            ),
                            "cuda_max_memory_reserved_bytes": torch.cuda.max_memory_reserved()
                            if torch.cuda.is_available()
                            else 0,
                        },
                        indent=2,
                    )
                )
            storage_guard(log_dir).run("training_completion.json", write_training_completion)


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
