"""Record fixed-action physics/observation traces; not a training or throughput run."""

import argparse
import json
from pathlib import Path
import sys

import _bootstrap

_bootstrap.setup()

from isaaclab.app import add_launcher_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--native", action="store_true")
parser.add_argument("--prune", action="store_true")
parser.add_argument("--steps", type=int, default=80)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--motion_file", required=True)
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
_bootstrap.ensure_urdf_physx_schemas_if_kitless(args)

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import launch_simulation
import whole_body_tracking.tasks  # noqa: F401
from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets
from whole_body_tracking.rsl_rl.utils.performance import prune_clean_command_observation


def main():
    task = "Tracking-Flat-A3U-Sonic-v0"
    cfg, _ = resolve_env_cfg_with_presets(task, hydra_args, play_mode=False)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 42
    cfg.sim.use_newton_actuators = args.native
    cfg.sim.device = args.device or "cuda:0"
    args.device = cfg.sim.device
    cfg.commands.motion.motion_file = args.motion_file
    if args.prune:
        assert prune_clean_command_observation(cfg, dict(prune_unused_buffers=True))
    arrays = {}

    def add(name, value):
        value = getattr(value, "torch", value)
        if isinstance(value, torch.Tensor):
            arrays.setdefault(name, []).append(value.detach().cpu().numpy().copy())

    with launch_simulation(cfg, args):
        _bootstrap.ensure_urdf_physx_schemas()
        wrapped = gym.make(task, cfg=cfg)
        env = wrapped.unwrapped
        obs, _ = wrapped.reset()
        robot = env.scene["robot"]
        meta = dict(native=args.native, pruned=args.prune, physics_handles_decimation=env._physics_handles_decimation,
                    physics_dt=env.physics_dt, control_dt=env.step_dt, decimation=cfg.decimation,
                    reward_terms=env.reward_manager.active_terms)

        def snapshot(obs):
            for key, value in obs.items():
                add("obs/" + key, value)
            for key in ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel",
                        "joint_acc", "computed_torque", "applied_torque", "joint_effort_limits", "joint_stiffness", "joint_damping"):
                add("robot/" + key, getattr(robot.data, key, None))
            for name, sensor in env.scene.sensors.items():
                for key in ("net_forces_w", "net_forces_w_history", "current_air_time", "current_contact_time"):
                    add("sensor/" + name + "/" + key, getattr(sensor.data, key, None))
            add("episode_length", env.episode_length_buf)

        snapshot(obs)
        n_actions = env.action_space.shape[-1]
        pattern = torch.arange(args.num_envs * n_actions, device=env.device).reshape(args.num_envs, n_actions)
        with torch.inference_mode():
            for step in range(args.steps):
                if step == args.steps // 2:
                    obs, _ = wrapped.reset()
                actions = 0.25 * torch.sin(pattern * 0.1 + step * 0.2)
                obs, reward, terminated, truncated, _ = wrapped.step(actions)
                snapshot(obs)
                add("reward", reward)
                add("reward_terms", env.reward_manager._step_reward)
                add("terminated", terminated)
                add("truncated", truncated)
            add("rng_cuda", torch.cuda.get_rng_state())
            add("rng_cpu", torch.get_rng_state())
        wrapped.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assert "robot/joint_pos" in arrays and "robot/applied_torque" in arrays
    assert any(key.endswith("net_forces_w_history") for key in arrays)
    np.savez_compressed(args.output, **{k: np.stack(v) for k, v in arrays.items()})
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print("TRACE_COMPLETE", meta, flush=True)


if __name__ == "__main__":
    main()
