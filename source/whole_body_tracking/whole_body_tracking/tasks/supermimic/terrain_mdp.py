"""Measured-depth observations and shared terrain labels for the terrain task.

The ray camera currently observes static terrain meshes. Robot self-occlusion
and RealSense stereo matching failures are not simulated by the ray caster;
depth noise/dropout here are only a first sensor approximation.
"""

import torch

from whole_body_tracking.supermimic.scene_terrain import rasterize_scene

from whole_body_tracking.supermimic.mdp.depth_camera import DepthCameraCfg, LocalMapCfg, camera_pose, project_depth_to_map
from whole_body_tracking.supermimic.mdp.geometry import angle_squared, heading, unit_quat
from whole_body_tracking.supermimic.mdp.terrain import TerrainMap, terrain_ids

from .mdp import tensor


def terrain_map(env):
    if not hasattr(env, "supermimic_terrain_map"):
        env.supermimic_terrain_map = rasterize_scene(TerrainMap, env.scene.terrain, env.cfg.terrain_map_resolution)
    return env.supermimic_terrain_map


def current_terrain_ids(env):
    return terrain_ids(env.scene.terrain)


def _record_camera_geometry(env, cache, ids, data, robot, camera_cfg):
    """Evaluate the actual sensor extrinsic only at its fresh capture time."""
    if not env.cfg.commands.motion.play_mode:
        return
    if "camera_parent_body_index" not in cache:
        cache["camera_parent_body_index"] = robot.body_names.index(camera_cfg.parent_body)
        cache["camera_geometry_pending"] = tensor(data.pos_w).new_zeros(5)
    parent = tensor(robot.data.body_link_pose_w)[ids, cache["camera_parent_body_index"]]
    expected_position, expected_quaternion = camera_pose(parent[:, :3], parent[:, 3:7], camera_cfg)
    position_error = (expected_position - tensor(data.pos_w)[ids]).norm(dim=-1)
    orientation_error = angle_squared(expected_quaternion, tensor(data.quat_w_ros)[ids]).sqrt()
    pending = cache["camera_geometry_pending"]
    pending[:3] += torch.stack((position_error.new_tensor(len(ids)), position_error.sum(), orientation_error.sum()))
    pending[3] = torch.maximum(pending[3], position_error.max())
    pending[4] = torch.maximum(pending[4], orientation_error.max())


def camera_geometry_metrics(env):
    """Consume fresh-frame FK/sensor agreement statistics for finite play.

    Call after observation collection. This never forces another sensor read
    and never compares a stale 10 Hz camera pose to a newer 50 Hz body pose.
    Repeated calls without another capture return an empty dictionary.
    """
    cache = getattr(env, "supermimic_depth_cache", {})
    pending = cache.get("camera_geometry_pending")
    if pending is None:
        return {}
    count, position_sum, orientation_sum, position_max, orientation_max = pending.tolist()
    if count == 0:
        return {}
    pending.zero_()
    return {
        "camera_geometry_samples": int(count),
        "camera_position_error_mean_m": position_sum / count,
        "camera_position_error_max_m": position_max,
        "camera_orientation_error_mean_rad": orientation_sum / count,
        "camera_orientation_error_max_rad": orientation_max,
    }


def terrain_scene_metadata(env):
    """One-time geometry/origin evidence for the finite play report."""
    scene = env.scene.terrain
    maps = terrain_map(env)
    ids = current_terrain_ids(env)
    origin_error = (tensor(env.scene.env_origins) - maps.origins[ids]).norm(dim=-1)
    mesh = scene.supermimic_mesh
    return {
        "terrain_shared_tile_count": int(maps.heights.shape[0]),
        "terrain_map_shape_yx": list(maps.heights.shape[1:]),
        "terrain_map_resolution_m": maps.resolution,
        "terrain_boundary_margin_m": float(env.cfg.terrain_boundary_margin),
        "terrain_map_source": "vertical raycast of retained physical collision mesh",
        "terrain_collision_mesh_vertices": len(mesh.vertices),
        "terrain_collision_mesh_faces": len(mesh.faces),
        "terrain_heightfield_conversion": all(
            cfg.convert_to_heightfield for cfg in scene.cfg.terrain_generator.sub_terrains.values()
        ),
        "terrain_origin_alignment_error_max_m": float(origin_error.max()),
        "terrain_initial_ids": ids.tolist(),
        "terrain_types": list(scene.cfg.terrain_generator.sub_terrains),
    }


@torch.no_grad()
def _update_depth_observation(env):
    if env.cfg.depth_map_history_seconds != 0:
        raise ValueError("Cross-frame terrain memory requires deployable odometry; simulator-pose fusion is disabled")
    robot = env.scene["robot"]
    # Manual reset writes invalidate Newton FK. Reading a body-pose accessor
    # refreshes the torso transform before the camera consumes its Newton site.
    if hasattr(robot.data, "body_link_pose_w"):
        tensor(robot.data.body_link_pose_w)
    root = tensor(robot.data.root_link_pose_w)
    camera = env.scene["depth_camera"]
    data = camera.data  # Public accessor refreshes only cameras whose period elapsed.
    frame = tensor(camera.frame)
    generation = torch.zeros_like(frame)
    if hasattr(env, "command_manager"):
        generation = getattr(env.command_manager.get_term("motion"), "reference_generation", generation)
    pose = torch.cat((root[:, :3], heading(unit_quat(root[:, 3:7]))), -1)
    map_cfg = LocalMapCfg()
    if not hasattr(env, "supermimic_depth_cache"):
        env.supermimic_depth_cache = {
            "frame": torch.full_like(frame, -1),
            "map": root.new_zeros((env.num_envs, 2, map_cfg.ny, map_cfg.nx)),
            "pose_world": pose.clone(),
            "pose": pose.clone(),
            "step": torch.full_like(frame, -1),
            "reset_generation": torch.full_like(frame, -1),
        }
    cache = env.supermimic_depth_cache
    step = int(env.common_step_counter)
    reset = env.episode_length_buf == 0
    # Repeated observation reads within the same control step must not redraw
    # noise, age memory, or move a stale camera map to a new anchor.
    fresh = (frame != cache["frame"]) | (generation != cache["reset_generation"]) | (reset & (cache["step"] != step))
    ids = fresh.nonzero().flatten()
    if len(ids) == 0:
        return cache
    depth = tensor(data.output["distance_to_image_plane"])[ids, ..., 0].clone()
    if not env.cfg.commands.motion.play_mode:
        noise = env.cfg.depth_noise_std
        dropout = env.cfg.depth_dropout_probability
        valid = depth > 0
        if noise > 0:
            depth = torch.where(valid, depth + torch.randn_like(depth) * noise, depth)
        if dropout > 0:
            depth.masked_fill_(torch.rand_like(depth) < dropout, 0.0)
    camera_cfg = DepthCameraCfg(**env.cfg.depth_camera_profile)
    _record_camera_geometry(env, cache, ids, data, robot, camera_cfg)
    measured = project_depth_to_map(
        depth,
        tensor(data.pos_w)[ids],
        tensor(data.quat_w_ros)[ids],
        pose[ids, :3],
        pose[ids, 3:7],
        camera_cfg,
        map_cfg,
    )
    cache["map"][ids] = measured
    cache["pose_world"][ids] = pose[ids]
    cache["pose"][ids] = pose[ids]
    cache["pose"][ids, :3] -= tensor(env.scene.env_origins)[ids]
    cache["frame"][ids] = frame[ids]
    cache["step"][ids] = step
    cache["reset_generation"][ids] = generation[ids]
    return cache


def depth_observation(env):
    """[B,2,15,21], ground-minus-map-anchor-z and observed-cell mask.

    This raw map retains its capture anchor until a new camera frame arrives;
    the online actor queries it with deployable ``DepthOdometry``. Simulator
    ``camera_map_pose`` is reserved for training labels and imagined alignment.
    """
    return _update_depth_observation(env)["map"]


def camera_map_pose(env):
    """Privileged [B,7] capture xyz + yaw xyzw for labels/imagination only."""
    return _update_depth_observation(env)["pose"]


depth_map_observation = depth_observation
