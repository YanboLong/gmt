"""Evaluate a SuperMimic checkpoint once on every full motion; --check launches no simulator."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

if "--check" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_bootstrap.setup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--motion_file", type=Path)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("logs/rsl_rl/supermimic_evaluation.json"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--bucket_by_length", action="store_true", help="Group similar clip lengths to reduce idle slots"
    )
    if "--check" in sys.argv:
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--viz", nargs="+", default=["none"])
    else:
        from isaaclab.app import add_launcher_args

        add_launcher_args(parser)
    overrides = [
        token
        for token in sys.argv[1:]
        if "=" in token and token.startswith(("env.", "physics=", "renderer=", "presets="))
    ]
    args, remaining = parser.parse_known_args([token for token in sys.argv[1:] if token not in overrides])
    overrides += remaining
    if args.num_envs <= 0:
        parser.error("--num_envs must be positive")
    if not args.check:
        if args.checkpoint is None:
            parser.error("--checkpoint is required unless using --check")
        _bootstrap.ensure_urdf_physx_schemas_if_kitless(args)

    import gymnasium as gym
    import torch
    import whole_body_tracking.tasks  # noqa: F401
    from whole_body_tracking.supermimic.evaluation import evaluate_clips, write_report
    from whole_body_tracking.supermimic.runner import robot_contract, validate_checkpoint, validate_contract
    from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets

    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        validate_checkpoint(checkpoint)
    task = checkpoint["contract"]["task"] if checkpoint else "Tracking-Flat-A3U-SuperMimic-v0"
    from whole_body_tracking.supermimic.protocol import FLAT_TASKS, GMT_FALL_RECOVERY_TASK, GMT_TASKS, policy_types

    if task not in FLAT_TASKS:
        raise ValueError("Use scripts/rsl_rl/play.py --task TASK --eval_steps N for terrain checkpoints")

    cfg_type, _, _, actor_type = policy_types(task)
    cfg, _ = resolve_env_cfg_with_presets(task, overrides, agent_cfg_entry_point=None)
    cfg.evaluation_mode()
    cfg.scene.num_envs, cfg.seed = args.num_envs, args.seed
    if args.device:
        cfg.sim.device = args.device
    args.device = cfg.sim.device
    if args.motion_file:
        cfg.commands.motion.motion_file = str(args.motion_file.resolve())
    if not Path(cfg.commands.motion.motion_file).exists():
        raise ValueError("Motion file/directory does not exist")
    cfg.validate()
    if checkpoint is not None:
        if checkpoint["contract"]["task"] != task:
            raise ValueError(
                "This full-clip benchmark is for the flat SuperMimic task. "
                "Evaluate terrain/depth checkpoints with scripts/rsl_rl/play.py "
                "--task Tracking-Terrain-A3U-SuperMimic-v0 --eval_steps N."
            )
        cfg.reward_body_velocity = checkpoint["contract"]["reward_body_velocity"]
        from whole_body_tracking.supermimic.task_config.mdp import restore_reward_configuration

        restore_reward_configuration(cfg, checkpoint["contract"], overrides)
        cfg.commands.motion.reset_hard_limits = checkpoint["config"].get("algorithm_revision", 2) >= 4
        if checkpoint["contract"].get("passive_foot", False) or task == GMT_FALL_RECOVERY_TASK:
            from whole_body_tracking.supermimic.task_config.mdp import restore_recovery_contract

            restore_recovery_contract(cfg, checkpoint["contract"], overrides)
    if args.check:
        print(
            json.dumps(
                dict(
                    task=task,
                    num_envs=args.num_envs,
                    motion_file=cfg.commands.motion.motion_file,
                    first_frame=0,
                    evaluate_each_motion_once=True,
                    time_limit=False,
                    sensor_noise=False,
                    friction=1.0,
                    simulation_launched=False,
                ),
                indent=2,
            )
        )
        return

    from isaaclab.app import launch_simulation

    agent_cfg = cfg_type(**checkpoint["config"])
    torch.manual_seed(args.seed)
    with launch_simulation(cfg, args):
        _bootstrap.ensure_urdf_physx_schemas()
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            if task in GMT_TASKS:
                from whole_body_tracking.supermimic.gmt_runner import gmt_robot_contract

                actual = gmt_robot_contract(env)
                validate_contract(actual, {key: checkpoint["contract"][key] for key in actual})
            else:
                actual = robot_contract(env)
                validate_contract(actual, {key: checkpoint["contract"][key] for key in actual})
            actor = actor_type(env.supermimic_math, agent_cfg).to(env.device)
            actor.load_state_dict(checkpoint["algorithm"]["actor"])
            started = time.perf_counter()
            results = evaluate_clips(env, actor, agent_cfg, bucket_by_length=args.bucket_by_length)
            summary = write_report(results, args.output, checkpoint=args.checkpoint, seed=args.seed)
            metadata = dict(
                evaluation_wall_s=time.perf_counter() - started,
                num_envs=env.num_envs,
                bucket_by_length=args.bucket_by_length,
                initialization_excluded=True,
            )
            if hasattr(env.supermimic_math, "recovery"):
                from dataclasses import asdict

                metadata["recovery"] = asdict(env.supermimic_math.recovery)
            args.output.with_suffix(".timing.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(json.dumps(summary, indent=2))
        finally:
            env.close()


if __name__ == "__main__":
    main()
