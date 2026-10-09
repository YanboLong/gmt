"""Replay a converted motion npz in Isaac Lab.

.. code-block:: bash

    python scripts/replay_npz.py --robot mirax2.1 --motion_file {motion}.npz
    uv run --extra isaacsim python scripts/replay_npz.py --robot mirax2.1 --motion_file {motion}.npz
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap

_bootstrap.setup()

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Replay converted motions.")
parser.add_argument("--motion_file", type=str, required=True, help="The path to the motion file.")
parser.add_argument(
    "--robot",
    type=_bootstrap.parse_robot,
    default="g1",
    help="Robot to replay (g1, mirax3, mirox1, mirax2_1 / mirax2.1).",
)
_bootstrap.add_physics_arg(parser)
add_launcher_args(parser)
_bootstrap.add_legacy_headless_arg(parser)
parser.set_defaults(visualizer=["kit"])
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
args_cli.require_kit = True


def run_simulator(sim, scene) -> None:
    import numpy as np
    import torch
    from isaaclab.assets import Articulation
    from whole_body_tracking.tasks.tracking.mdp.commands import MotionLoader

    robot: Articulation = scene["robot"]
    sim_dt = sim.get_physics_dt()
    motion = MotionLoader(
        args_cli.motion_file,
        torch.tensor([0], dtype=torch.long, device=sim.device),
        sim.device,
    )
    time_steps = torch.zeros(scene.num_envs, dtype=torch.long, device=sim.device)

    while sim.is_headless_or_exist_active_visualizer():
        time_steps += 1
        reset_ids = time_steps >= motion.time_step_total
        time_steps[reset_ids] = 0

        root_states = robot.data.default_root_state.torch.clone()
        root_states[:, :3] = motion.body_pos_w[time_steps][:, 0] + scene.env_origins[:, None, :]
        root_states[:, 3:7] = motion.body_quat_w[time_steps][:, 0]
        root_states[:, 7:10] = motion.body_lin_vel_w[time_steps][:, 0]
        root_states[:, 10:] = motion.body_ang_vel_w[time_steps][:, 0]

        robot.write_root_state_to_sim(root_states)
        robot.write_joint_state_to_sim(motion.joint_pos[time_steps], motion.joint_vel[time_steps])
        scene.write_data_to_sim()
        sim.render()  # We don't want physics (sim.step()).
        scene.update(sim_dt)

        pos_lookat = root_states[0, :3].cpu().numpy()
        if time_steps[0] == 1:
            sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)
            print("[INFO] Resetting environment")


def main() -> None:
    with launch_simulation(_bootstrap.make_cli_physics_cfg(args_cli), args_cli) as physics_cfg:
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene
        from isaaclab.sim import SimulationContext

        sim_cfg = _bootstrap.make_kit_sim_cfg(dt=0.02, device=args_cli.device, physics_cfg=physics_cfg)
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(_bootstrap.make_replay_scene_cfg(args_cli.robot))
        sim.reset()
        run_simulator(sim, scene)


if __name__ == "__main__":
    main()
