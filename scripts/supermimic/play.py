"""Play an A3U SuperMimic checkpoint with the same observation/goal preprocessing."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_bootstrap.setup()

from isaaclab.app import add_launcher_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--task",
    choices=(
        "Tracking-Flat-A3U-SuperMimic-v0",
        "Tracking-Terrain-A3U-SuperMimic-v0",
        "Tracking-Flat-A3U-SuperMimic-gmt-v0",
        "Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0",
        "Tracking-Terrain-A3U-SuperMimic-gmt-v0",
    ),
)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--max_steps", type=int, default=1000)
parser.add_argument("--eval_steps", type=int, default=0, help="Evaluate this many steps and report completed episodes.")
parser.add_argument("--train_env_cfg", action="store_true", help="Keep the training environment's randomizations.")
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--skip_export", action="store_true", help="Compatibility option; SuperMimic exports at save time.")
parser.add_argument("--sensor_noise", action="store_true")
add_launcher_args(parser)
_bootstrap.add_legacy_headless_arg(parser)
# Extract Hydra tokens before argparse's variadic --viz can consume them.
overrides = [
    token
    for token in sys.argv[1:]
    if "=" in token and token.startswith(("agent.", "env.", "physics=", "renderer=", "presets="))
]
args, remaining = parser.parse_known_args([token for token in sys.argv[1:] if token not in overrides])
overrides += remaining
if args.max_steps < 0 or args.eval_steps < 0 or args.num_envs < 1:
    parser.error("Step limits must be nonnegative and num_envs must be positive")
if args.video:
    args.enable_cameras = True
_bootstrap.ensure_urdf_physx_schemas_if_kitless(args)

import gymnasium as gym
import torch
import whole_body_tracking.tasks  # noqa: F401
from isaaclab.app import launch_simulation
from whole_body_tracking.supermimic.runner import (
    EpisodeStatistics,
    PolicyHistory,
    robot_contract,
    validate_checkpoint,
    validate_contract,
)
from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets


def main():
    # CPU memory mapping avoids loading the optimizer/world-model checkpoint
    # tensors onto the GPU. Playback instantiates only the actor and perception.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    validate_checkpoint(checkpoint)
    task = checkpoint["contract"]["task"]
    if args.task is not None and args.task != task:
        raise ValueError(f"Requested task {args.task} does not match checkpoint task {task}")
    from whole_body_tracking.supermimic.protocol import GMT_FALL_RECOVERY_TASK, GMT_TASKS, actor_goal, policy_types

    cfg_type, _, _, actor_type = policy_types(task)
    depth = "-Terrain-" in task
    is_gmt = task in GMT_TASKS
    cfg, _ = resolve_env_cfg_with_presets(task, overrides, play_mode=not args.train_env_cfg, agent_cfg_entry_point=None)
    cfg.scene.num_envs = args.num_envs
    cfg.commands.motion.motion_file = str(Path(args.motion_file).resolve())
    if args.device:
        cfg.sim.device = args.device
    args.device = cfg.sim.device
    cfg.reward_body_velocity = checkpoint["contract"]["reward_body_velocity"]
    from whole_body_tracking.supermimic.task_config.mdp import restore_reward_configuration

    restore_reward_configuration(cfg, checkpoint["contract"], overrides)
    cfg.commands.motion.reset_hard_limits = checkpoint["config"].get("algorithm_revision", 2) >= 4
    if checkpoint["contract"].get("passive_foot", False) or task == GMT_FALL_RECOVERY_TASK:
        from whole_body_tracking.supermimic.task_config.mdp import restore_recovery_contract

        restore_recovery_contract(
            cfg, checkpoint["contract"], overrides, training_randomization=args.train_env_cfg
        )
    if depth:
        from whole_body_tracking.supermimic.mdp.depth_camera import DepthCameraCfg, LocalMapCfg
        from whole_body_tracking.supermimic.depth_inference import restore_reference_contract

        agent_cfg = cfg_type(**checkpoint["config"])
        perception_contract = checkpoint["contract"]["perception"]
        # Recreate trained calibration unless the caller explicitly requests an
        # override. Overrides must still pass the observation-contract check.
        if not any(token.startswith("env.depth_camera_profile") for token in overrides):
            cfg.depth_camera_profile = perception_contract["camera"]
        if not any(token.startswith("env.depth_camera_update_period=") for token in overrides):
            cfg.depth_camera_update_period = perception_contract["update_period"]
        cfg.configure_depth_camera()
        validate_contract(asdict(DepthCameraCfg(**cfg.depth_camera_profile)), perception_contract["camera"])
        validate_contract(asdict(LocalMapCfg()), perception_contract["map"])
        if cfg.depth_camera_update_period != perception_contract["update_period"]:
            raise ValueError("Playback camera period differs from the trained perception contract")
        restore_reference_contract(cfg, agent_cfg, checkpoint["contract"].get("reference_adaptation"), overrides)
    else:
        agent_cfg = cfg_type(**checkpoint["config"])
    agent_cfg.validate()
    log_dir = str(args.checkpoint.resolve().parent)
    if args.video:
        from isaaclab_rl.entrypoints.common import apply_video_recording, pre_launch_video_config

        pre_launch_video_config(cfg, args_cli=args)
        cfg.log_dir = log_dir
        apply_video_recording(cfg, log_dir, args, subdir="play", checkpoint_path=str(args.checkpoint))
    with launch_simulation(cfg, args):
        _bootstrap.ensure_urdf_physx_schemas()
        env = gym.make(task, cfg=cfg, render_mode="rgb_array" if args.video else None).unwrapped
        try:
            if is_gmt:
                from whole_body_tracking.supermimic.gmt_runner import gmt_robot_contract

                actual = gmt_robot_contract(env)
            else:
                actual = robot_contract(env)
            actual["task"] = task
            # Terrain geometry may intentionally change for evaluation. Robot and
            # observation contracts stay strict; terrain truth never enters actor inference.
            validate_contract(actual, {key: checkpoint["contract"][key] for key in actual})
            math = env.supermimic_math
            if depth:
                from whole_body_tracking.supermimic.depth_inference import DepthPlaybackPolicy, merge_camera_geometry
                from whole_body_tracking.supermimic.learning.depth_models import DepthMapRefiner
                from whole_body_tracking.tasks.supermimic.mdp import tensor
                from whole_body_tracking.tasks.supermimic.terrain_mdp import (
                    camera_geometry_metrics,
                    terrain_scene_metadata,
                )

                actor = actor_type(math, agent_cfg, 2 * LocalMapCfg().ny * LocalMapCfg().nx).to(env.device)
                perception = DepthMapRefiner(agent_cfg.perception_width, agent_cfg.perception_max_residual).to(
                    env.device
                )
                perception.load_state_dict(checkpoint["algorithm"]["perception"])
                perception.eval()
                policy = DepthPlaybackPolicy(
                    math, agent_cfg, actor, perception, env.num_envs, env.step_dt, sensor_noise=args.sensor_noise
                )
            else:
                actor = actor_type(math, agent_cfg).to(env.device)
                history = PolicyHistory(math, agent_cfg.history_length, noisy=args.sensor_noise)
            actor.load_state_dict(checkpoint["algorithm"]["actor"])
            actor.eval()
            cmd = env.command_manager.get_term("motion")
            limit = args.eval_steps or args.max_steps
            episodes = EpisodeStatistics(env.num_envs, env.device, window=max(100, limit * env.num_envs))
            geometry = {}
            timestep = 0
            with torch.no_grad():
                obs, _ = env.reset()
                if depth and args.eval_steps:
                    geometry.update(terrain_scene_metadata(env))
                    merge_camera_geometry(geometry, camera_geometry_metrics(env))
                reset = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
                while env.sim.is_headless_or_exist_active_visualizer() and (not limit or timestep < limit):
                    remaining = cmd.motion_lengths[cmd.motion_indices] - cmd.time_steps - 1
                    if "time_out" in env.termination_manager.active_terms:
                        remaining = torch.minimum(remaining, env.max_episode_length - env.episode_length_buf)
                    if depth:
                        reference, _ = cmd.raw_reference(
                            cmd.motion_indices, cmd.time_steps, agent_cfg.future_frames + 1
                        )
                        action = policy(
                            obs["state"],
                            obs["context"],
                            reference,
                            obs["depth_map"],
                            tensor(env.scene["depth_camera"].frame),
                            reset,
                        )
                    else:
                        reference, _ = cmd.reference_bank.frames(
                            cmd.motion_indices, cmd.time_steps, agent_cfg.future_frames + 1
                        )
                        history.push(obs["state"], obs["context"], reference[:, 0], reset)
                        action = actor(history.value, actor_goal(math, obs["state"], reference))
                    if not torch.isfinite(action).all():
                        raise FloatingPointError("Non-finite SuperMimic playback actions")
                    obs, reward, terminated, truncated, _ = env.step(action)
                    if depth and args.eval_steps:
                        merge_camera_geometry(geometry, camera_geometry_metrics(env))
                    episodes.update(
                        reward,
                        terminated,
                        truncated,
                        env.supermimic_reward_terms,
                        env.supermimic_tracking_metrics,
                        env.supermimic_termination_reasons,
                        remaining_steps=remaining,
                    )
                    reset = terminated | truncated
                    timestep += 1
                    if args.video and timestep >= args.video_length:
                        break
            summary = episodes.metrics()
            if args.eval_steps:
                print(f"[eval] deterministic policy, {timestep} steps, {episodes.count} finished episodes")
                for name, value in sorted(summary.items()):
                    print(f"[eval] {name}: {value:.6g}")
                for name, value in geometry.items():
                    print(f"[eval] {name}: {value}")
            Path(log_dir, "playback_completion.json").write_text(
                json.dumps(
                    {
                        "task": task,
                        "checkpoint": str(args.checkpoint.resolve()),
                        "completed_steps": timestep,
                        "num_envs": env.num_envs,
                        "physics": type(cfg.sim.physics).__name__,
                        "finished_episodes": episodes.count,
                        "metrics": summary,
                        "geometry": geometry,
                        "reference_adaptation": checkpoint["contract"].get("reference_adaptation"),
                        "recovery": asdict(math.recovery) if hasattr(math, "recovery") else None,
                        "actor_inputs": "proprioception, original reference, camera map, FK/IMU odometry"
                        if depth
                        else "proprioception, original reference",
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"[PLAY] Completed {timestep} control steps")
        finally:
            env.close()


if __name__ == "__main__":
    main()
