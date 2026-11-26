"""Script to play a checkpoint of an RL agent from RSL-RL."""

"""Resolve env cfg first, then launch Isaac Sim via launch_simulation."""

import argparse
import json
import os
import sys
from pathlib import Path


def _dispatch_supermimic():
    """Select the existing algorithm player before constructing a PPO runner."""
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--task")
    selection, _ = selector.parse_known_args(sys.argv[1:])
    if selection.task in {
        "Tracking-Flat-A3U-SuperMimic-v0",
        "Tracking-Terrain-A3U-SuperMimic-v0",
        "Tracking-Flat-A3U-SuperMimic-gmt-v0",
        "Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0",
        "Tracking-Terrain-A3U-SuperMimic-gmt-v0",
    }:
        player = Path(__file__).resolve().parents[1] / "supermimic/play.py"
        os.execv(sys.executable, [sys.executable, str(player), *sys.argv[1:]])


_dispatch_supermimic()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_bootstrap.setup()

from isaaclab.app import add_launcher_args

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with RSL-RL.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many control steps; 0 runs continuously.")
parser.add_argument("--skip_export", action="store_true", help="Skip optional ONNX export during playback.")
parser.add_argument("--eval_report", help="Write deterministic evaluation metrics as JSON to this path.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible evaluation resets.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--train_env_cfg",
    action="store_true",
    default=False,
    help="Play with the training environment configuration as-is, skipping play-mode overrides.",
)
parser.add_argument(
    "--eval_steps",
    type=int,
    default=0,
    help="If > 0, run the deterministic policy for this many steps, print episode-averaged metrics and exit.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append Isaac Lab 3.0 launcher args
add_launcher_args(parser)
_bootstrap.add_legacy_headless_arg(parser)
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

"""Rest everything follows."""

_bootstrap.ensure_urdf_physx_schemas_if_kitless(args_cli)

import pathlib

import gymnasium as gym
import torch

# Import extensions to set up environment tasks.
# Delay DirectMARLEnv / exporter / runner imports until after SimulationApp.
import whole_body_tracking.tasks  # noqa: F401
from isaaclab.app import launch_simulation
from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab_rl.entrypoints.common import apply_video_recording, pre_launch_video_config
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from whole_body_tracking.utils.checkpoint_paths import get_checkpoint_path, run_directory
from isaaclab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point", play_mode=not args_cli.train_env_cfg)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.seed = agent_cfg.seed
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    args_cli.device = env_cfg.sim.device
    if args_cli.disable_fabric:
        env_cfg.sim.use_fabric = False

    print(f"[INFO]: Physics backend cfg: {type(env_cfg.sim.physics).__name__}")
    print(f"[INFO]: Renderer cfg: {type(getattr(env_cfg, 'renderer', None)).__name__}")

    # specify directory for logging experiments
    log_root_path = str(_bootstrap.training_log_root(agent_cfg.experiment_name))

    if args_cli.wandb_path:
        import wandb

        run_path = args_cli.wandb_path

        api = wandb.Api()
        if "model" in args_cli.wandb_path:
            run_path = "/".join(args_cli.wandb_path.split("/")[:-1])
        wandb_run = api.run(run_path)
        # loop over files in the run
        files = [file.name for file in wandb_run.files() if "model" in file.name]
        # files are all model_xxx.pt find the largest filename
        if "model" in args_cli.wandb_path:
            file = args_cli.wandb_path.split("/")[-1]
        else:
            file = max(files, key=lambda x: int(x.split("_")[1].split(".")[0]))

        wandb_file = wandb_run.file(str(file))
        wandb_file.download("./logs/rsl_rl/temp", replace=True)

        print(f"[INFO]: Loading model checkpoint from: {run_path}/{file}")
        resume_path = f"./logs/rsl_rl/temp/{file}"

        if args_cli.motion_file is not None:
            print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
            env_cfg.commands.motion.motion_file = args_cli.motion_file

        art = next((a for a in wandb_run.used_artifacts() if a.type == "motions"), None)
        if art is None:
            print("[WARN] No model artifact found in the run.")
        else:
            env_cfg.commands.motion.motion_file = str(pathlib.Path(art.download()) / "motion.npz")

    else:
        if args_cli.motion_file is not None:
            print(f"[INFO]: Using motion file from CLI: {args_cli.motion_file}")
            env_cfg.commands.motion.motion_file = args_cli.motion_file

        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")

    log_dir = str(run_directory(resume_path))
    pre_launch_video_config(env_cfg, args_cli=args_cli)
    env_cfg.log_dir = log_dir
    apply_video_recording(env_cfg, log_dir, args_cli, subdir="play", checkpoint_path=resume_path)

    with launch_simulation(env_cfg, args_cli):
        # create isaac environment
        _bootstrap.ensure_urdf_physx_schemas()
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
        from whole_body_tracking.utils.robot_layout import record_robot_layout

        record_robot_layout(env.unwrapped, log_dir, playback=True)

        from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
        from whole_body_tracking.utils.exporter import attach_onnx_metadata, export_motion_policy_as_onnx
        from whole_body_tracking.utils.my_on_policy_runner import MotionOnPolicyRunner as OnPolicyRunner

        # convert to single-agent instance if required by the RL algorithm
        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        # Evaluation may use one GPU and a different motion selection than the
        # multi-node training pool; optimizer/pool resume contracts do not apply.
        ppo_runner.load(resume_path, load_optimizer=False)

        # obtain the trained policy for inference
        policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

        # export policy to onnx/jit
        if not args_cli.skip_export:
            export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
            export_motion_policy_as_onnx(
                env.unwrapped,
                ppo_runner.alg.policy,
                normalizer=ppo_runner.obs_normalizer,
                path=export_model_dir,
                filename="policy.onnx",
            )
            attach_onnx_metadata(
                env.unwrapped, args_cli.wandb_path if args_cli.wandb_path else "none", export_model_dir
            )

        # reset environment
        from whole_body_tracking.rsl_rl.env import split_rsl_rl_obs

        obs, _ = split_rsl_rl_obs(env.get_observations())
        timestep = 0
        sim = env.unwrapped.sim
        # extras["log"] is only refreshed on steps with resets; weight by the number of finished episodes.
        eval_metric_sums: dict[str, float] = {}
        eval_termination_fracs: dict[str, float] = {}
        eval_episodes = 0
        first_active = torch.ones(env.num_envs, dtype=torch.bool, device=env.unwrapped.device)
        first_rewards = torch.zeros(env.num_envs, device=env.unwrapped.device)
        first_lengths = torch.zeros_like(first_rewards)
        step_reward_sum = 0.0
        # simulate environment
        while sim.is_headless_or_exist_active_visualizer():
            # run everything in inference mode
            with torch.inference_mode():
                # agent stepping
                actions = policy(obs)
                if not torch.isfinite(actions).all():
                    raise FloatingPointError("Non-finite playback actions")
                # env stepping
                obs, reward, dones, extras = env.step(actions)
                obs, _ = split_rsl_rl_obs(obs, extras)
                if not torch.isfinite(obs).all() or not torch.isfinite(reward).all():
                    raise FloatingPointError("Non-finite playback observations or rewards")
            timestep += 1
            if args_cli.eval_steps > 0:
                first_rewards += reward * first_active
                first_lengths += first_active
                first_active &= ~dones.bool()
                step_reward_sum += reward.sum().item()
                num_done = int(dones.sum().item())
                if num_done > 0:
                    eval_episodes += num_done
                    for key, value in extras.get("log", {}).items():
                        value = float(value.item() if isinstance(value, torch.Tensor) else value)
                        if key.startswith("Metrics/"):
                            eval_metric_sums[key] = eval_metric_sums.get(key, 0.0) + value * num_done
                        elif key.startswith("Episode_Termination/"):
                            # already a fraction over all envs of how their latest episode ended
                            eval_termination_fracs[key] = value
                if timestep >= args_cli.eval_steps:
                    break
            if args_cli.max_steps and timestep >= args_cli.max_steps:
                break
            # Exit the play loop after recording one video
            if args_cli.video and timestep == args_cli.video_length:
                break

        if args_cli.eval_steps > 0:
            print(f"[eval] deterministic policy, {timestep} steps, {eval_episodes} finished episodes")
            if eval_episodes > 0:
                for key in sorted(eval_termination_fracs):
                    print(f"[eval] {key}: {eval_termination_fracs[key]:.4f}")
                for key in sorted(eval_metric_sums):
                    print(f"[eval] {key}: {eval_metric_sums[key] / eval_episodes:.4f}")
            motion = env.unwrapped.command_manager.get_term("motion")
            report = {
                "checkpoint": str(Path(resume_path).resolve()), "seed": env_cfg.seed,
                "steps": timestep, "num_envs": env.num_envs, "completed_episodes": eval_episodes,
                "catalogue_hash": getattr(motion, "catalogue_hash", None),
                "fixed_assignments": getattr(motion.cfg, "fixed_eval_assignments", False),
                "mean_step_reward": step_reward_sum / (timestep * env.num_envs),
                # Equal weight per environment, including still-live first episodes.
                "first_episode_reward": first_rewards.mean().item(),
                "first_episode_length": first_lengths.mean().item(),
                "first_episode_censored_fraction": first_active.float().mean().item(),
                "episode_metrics": {key: value / eval_episodes for key, value in eval_metric_sums.items()},
                "latest_termination_fractions": eval_termination_fracs,
            }
            report_path = Path(args_cli.eval_report) if args_cli.eval_report else Path(log_dir, "evaluations", Path(resume_path).stem + ".json")
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            print(f"[eval] Saved report: {report_path}")

        Path(log_dir, "playback_completion.json").write_text(
            json.dumps(
                {
                    "completed_steps": timestep,
                    "physics": type(env_cfg.sim.physics).__name__,
                    "num_envs": env_cfg.scene.num_envs,
                    "checkpoint": resume_path,
                    "layout_verified": Path(log_dir, "robot_layout.json").exists(),
                },
                indent=2,
            )
        )
        print(f"[PLAY] Completed {timestep} control steps")
        # close the simulator
        env.close()


if __name__ == "__main__":
    main()
