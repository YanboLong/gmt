"""Play an A3U SuperMimic checkpoint with the same observation/goal preprocessing."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_bootstrap.setup()

from isaaclab.app import add_launcher_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--motion_file", required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--max_steps", type=int, default=1000)
parser.add_argument("--sensor_noise", action="store_true")
add_launcher_args(parser)
# Extract Hydra tokens before argparse's variadic --viz can consume them.
overrides = [
    token
    for token in sys.argv[1:]
    if "=" in token and token.startswith(("agent.", "env.", "physics=", "renderer=", "presets="))
]
args, remaining = parser.parse_known_args([token for token in sys.argv[1:] if token not in overrides])
overrides += remaining
_bootstrap.ensure_urdf_physx_schemas_if_kitless(args)

import gymnasium as gym
import torch
import whole_body_tracking.tasks  # noqa: F401
from isaaclab.app import launch_simulation
from whole_body_tracking.supermimic.config import SuperMimicCfg
from whole_body_tracking.supermimic.models import MotionPolicy
from whole_body_tracking.supermimic.runner import PolicyHistory, robot_contract, validate_checkpoint, validate_contract
from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets


def main():
    task = "Tracking-Flat-A3U-SuperMimic-v0"
    cfg, _ = resolve_env_cfg_with_presets(task, overrides, play_mode=True, agent_cfg_entry_point=None)
    cfg.scene.num_envs = args.num_envs
    cfg.commands.motion.motion_file = str(Path(args.motion_file).resolve())
    if args.device:
        cfg.sim.device = args.device
    args.device = cfg.sim.device
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    validate_checkpoint(checkpoint)
    cfg.reward_body_velocity = checkpoint["contract"]["reward_body_velocity"]
    cfg.commands.motion.reset_hard_limits = checkpoint["config"].get("algorithm_revision", 2) >= 4
    agent_cfg = SuperMimicCfg(**checkpoint["config"])
    with launch_simulation(cfg, args):
        _bootstrap.ensure_urdf_physx_schemas()
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            validate_contract(robot_contract(env), checkpoint["contract"])
            math = env.supermimic_math
            actor = MotionPolicy(math, agent_cfg).to(env.device)
            actor.load_state_dict(checkpoint["algorithm"]["actor"])
            actor.eval()
            history = PolicyHistory(math, agent_cfg.history_length, noisy=args.sensor_noise)
            cmd = env.command_manager.get_term("motion")
            with torch.no_grad():
                obs, _ = env.reset()
                ref, _ = cmd.reference_bank.frames(cmd.motion_indices, cmd.time_steps, 1)
                history.push(obs["state"], obs["context"], ref[:, 0])
                for _ in range(args.max_steps):
                    reference, _ = cmd.reference_bank.frames(
                        cmd.motion_indices, cmd.time_steps, agent_cfg.future_frames + 1
                    )
                    action = actor(history.value, math.goal(reference[:, 0], reference[:, 1:]))
                    obs, _, terminated, truncated, _ = env.step(action)
                    ref, _ = cmd.reference_bank.frames(cmd.motion_indices, cmd.time_steps, 1)
                    history.push(obs["state"], obs["context"], ref[:, 0], terminated | truncated)
        finally:
            env.close()


if __name__ == "__main__":
    main()
