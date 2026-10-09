# Copyright (c) 2022-2026, whole_body_tracking Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Headless smoke: create a tracking env, reset, and step a few times."""

from __future__ import annotations

import argparse
import sys

import _bootstrap

_bootstrap.setup()

from isaaclab.app import add_launcher_args

parser = argparse.ArgumentParser(description="whole_body_tracking Isaac Lab 3.0 env smoke test.")
parser.add_argument("--task", type=str, default="Tracking-Flat-G1-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_steps", type=int, default=8)
parser.add_argument(
    "--train_env_cfg",
    action="store_true",
    default=False,
    help="Use training env cfg as-is (skip play_mode overrides).",
)
parser.add_argument("--motion_file", type=str, default=None, help="Optional motion npz/npy path.")
add_launcher_args(parser)
_bootstrap.add_legacy_headless_arg(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
_bootstrap.ensure_urdf_physx_schemas_if_kitless(args_cli)

from isaaclab.app import launch_simulation  # noqa: E402
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import whole_body_tracking.tasks  # noqa: E402, F401
from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets  # noqa: E402


def main() -> None:
    env_cfg, _ = resolve_env_cfg_with_presets(
        args_cli.task, hydra_args, play_mode=not args_cli.train_env_cfg
    )
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    args_cli.device = env_cfg.sim.device
    if args_cli.motion_file is not None:
        env_cfg.commands.motion.motion_file = args_cli.motion_file

    print(f"[SMOKE] task={args_cli.task}")
    print(f"[SMOKE] physics={type(env_cfg.sim.physics).__name__}")
    print(f"[SMOKE] renderer={type(getattr(env_cfg, 'renderer', None)).__name__}")

    with launch_simulation(env_cfg, args_cli):
        _bootstrap.ensure_urdf_physx_schemas()
        env = gym.make(args_cli.task, cfg=env_cfg)
        obs, _ = env.reset()
        act_dim = env.unwrapped.action_space.shape[-1]
        for step in range(args_cli.num_steps):
            actions = 2.0 * torch.rand(env.unwrapped.num_envs, act_dim, device=env.unwrapped.device) - 1.0
            obs, reward, terminated, truncated, info = env.step(actions)
            if step == 0:
                print(f"[SMOKE] obs type={type(obs)}")
                print(f"[SMOKE] reward mean={float(reward.mean().item()):.4f}")
        env.close()
        print("[SMOKE] OK")


if __name__ == "__main__":
    main()
