"""Actor-only depth playback using the same camera/FK/IMU path as collection."""

import torch

from .mdp.depth_camera import LocalMapCfg
from .mdp.depth_geometry import query_depth_map
from .mdp.depth_odometry import DepthOdometry
from .runner import PolicyHistory


def restore_reference_contract(env_cfg, agent_cfg, contract, overrides=()):
    """Restore trained reward/reference geometry and reject incompatible overrides."""
    if contract is None:
        raise ValueError("Depth checkpoint is missing its reference_adaptation contract; save a current checkpoint")
    if contract.get("velocity") != "source velocity plus central difference of terrain correction":
        raise ValueError("Unsupported terrain reference velocity convention in checkpoint")
    fields = (
        (
            env_cfg.commands.motion,
            "terrain_ik_iterations",
            "env.commands.motion.terrain_ik_iterations",
            "ik_iterations",
        ),
        (
            env_cfg.commands.motion,
            "terrain_ik_chunk_size",
            "env.commands.motion.terrain_ik_chunk_size",
            "ik_chunk_size",
        ),
        (env_cfg.commands.motion, "reference_padding", "env.commands.motion.reference_padding", "padding"),
        (env_cfg, "terrain_boundary_margin", "env.terrain_boundary_margin", "boundary_margin"),
    )
    for owner, attribute, path, key in fields:
        expected = contract[key]
        if not any(token.lstrip("+").startswith(path + "=") for token in overrides):
            setattr(owner, attribute, expected)
        if getattr(owner, attribute) != expected:
            raise ValueError(f"Playback {path} differs from the trained reference_adaptation contract")
    if agent_cfg.reference_padding != contract["padding"]:
        raise ValueError("Checkpoint agent.reference_padding differs from its reference_adaptation contract")


def merge_camera_geometry(total, fresh):
    """Merge fresh-frame diagnostics with sample-weighted means and running maxima."""
    new_count = fresh.get("camera_geometry_samples", 0)
    if not new_count:
        return
    old_count = total.get("camera_geometry_samples", 0)
    for quantity, unit in (("position", "m"), ("orientation", "rad")):
        mean = f"camera_{quantity}_error_mean_{unit}"
        maximum = f"camera_{quantity}_error_max_{unit}"
        total[mean] = (total.get(mean, 0) * old_count + fresh[mean] * new_count) / (old_count + new_count)
        total[maximum] = max(total.get(maximum, 0), fresh[maximum])
    total["camera_geometry_samples"] = old_count + new_count


class DepthPlaybackPolicy:
    """Stateful deployment preprocessing with no world model or terrain truth.

    ``reference`` is the original command in the episode's reference frame, not
    the privileged terrain-adapted reward target. ``projected_map`` contains only
    measured camera points. Current/capture simulator positions are never an
    input to map querying: short-interval displacement comes from foot FK + IMU.
    """

    def __init__(self, math, cfg, actor, perception, num_envs, dt, *, sensor_noise=False):
        self.math, self.actor, self.perception = math, actor, perception
        self.map_cfg = LocalMapCfg()
        self.history = PolicyHistory(math, cfg.history_length, noisy=sensor_noise)
        self.odometry = DepthOdometry(math, num_envs, dt)
        self.query_pose = None
        self.observed_features = None

    @torch.no_grad()
    def __call__(self, state, context, reference, projected_map, camera_frame, reset=None):
        history = self.history.push(state, context, reference[:, 0], reset)
        query = self.odometry.update(state, camera_frame, reset)
        origin = torch.zeros_like(query)
        origin[:, 6] = 1
        projected = projected_map.reshape(len(state), 2, self.map_cfg.ny, self.map_cfg.nx).float()
        refined = self.perception(projected)
        features = query_depth_map(refined, origin, query, self.map_cfg).flatten(1)
        from .protocol import actor_goal

        goal = actor_goal(self.math, state, reference)
        self.query_pose, self.observed_features = query, features
        action = self.actor(history, goal, features)
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite depth playback actions")
        return action
