"""Persist and check policy joint ordering across physics backends."""
import json
from pathlib import Path


def record_robot_layout(env, directory, *, playback=False):
    robot = env.scene['robot']
    motion = env.command_manager.get_term('motion')
    layout = dict(joint_names=list(robot.joint_names), body_names=list(robot.body_names),
                  tracked_body_names=list(motion.cfg.body_names), action_dim=env.action_manager.total_action_dim)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    training_path = directory / 'robot_layout.json'
    target = directory / ("play_robot_layout.json" if playback else "robot_layout.json")
    target.write_text(json.dumps(layout, indent=2) + "\n")
    if playback and training_path.exists():
        expected = json.loads(training_path.read_text())
        for key in ('joint_names', 'body_names', 'tracked_body_names', 'action_dim'):
            if layout[key] != expected[key]:
                raise ValueError(f'Playback {key} differs from training checkpoint layout')
    print(f'[LAYOUT] {target}: {len(layout["joint_names"])} joints, {len(layout["tracked_body_names"])} tracked bodies')
