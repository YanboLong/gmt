"""Depth task adapter for GMT's existing SuperMimic training/logging lifecycle."""

import hashlib
from dataclasses import asdict

import torch

from .learning.depth_algorithm import DepthSuperMimic
from .mdp.depth_camera import DepthCameraCfg, LocalMapCfg
from .mdp.depth_geometry import MIN_QUERY_COVERAGE
from .mdp.depth_odometry import DepthOdometry
from .metrics import TRACKING_METRICS
from .learning.replay import ReplayBuffer
from .runner import SuperMimicRunner, robot_contract

TASK = "Tracking-Terrain-A3U-SuperMimic-v0"
EXTRA_FIELDS = ("depth_map", "map_pose", "query_pose", "terrain_id", "reference_origin")


class DepthSuperMimicRunner(SuperMimicRunner):
    def __init__(self, env, cfg, log_dir):
        super().__init__(env, cfg, log_dir)
        self.odometry = DepthOdometry(self.math, env.num_envs, env.step_dt)
        self._odometry_update = self.odometry.update
        if cfg.compile_kernels:
            self._odometry_update = torch.compile(self.odometry.update, backend=cfg.compile_backend, fullgraph=True)
        self._odom_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        if cfg.flat_checkpoint and not cfg.resume:
            self.algorithm.initialize_flat(cfg.flat_checkpoint, robot_contract(env))

    def make_algorithm(self):
        from whole_body_tracking.tasks.supermimic.terrain_mdp import terrain_map

        if self.cfg.reference_padding != self.command.cfg.reference_padding:
            raise ValueError("agent.reference_padding and env.commands.motion.reference_padding must match")
        algorithm = DepthSuperMimic(
            self.math, self.cfg, terrain_map(self.env), boundary_margin=self.env.cfg.terrain_boundary_margin
        )
        # Real reset/reward and imagination share exactly the same IK solver.
        algorithm.adapter = self.command._ensure_adapter()
        return algorithm

    def make_replay(self):
        return ReplayBuffer(
            self.cfg.replay_steps,
            self.env.num_envs,
            self.env.device if self.cfg.replay_device in {"gpu", "cuda"} else self.cfg.replay_device,
            extra_fields=EXTRA_FIELDS + (("physics_valid",) if getattr(getattr(self.env, "cfg", None), "passive_foot", False) else ()),
        )

    def make_contract(self):
        result = super().make_contract()
        result["task"] = TASK
        terrain = self.algorithm.terrain
        digest = hashlib.sha256()
        for value in (terrain.heights, terrain.origins, terrain.lower_xy):
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        result["terrain"] = {
            "sha256": digest.hexdigest(),
            "resolution": terrain.resolution,
            "shape": list(terrain.heights.shape),
        }
        result["reference_adaptation"] = {
            "ik_iterations": self.command.cfg.terrain_ik_iterations,
            "ik_chunk_size": self.command.cfg.terrain_ik_chunk_size,
            "padding": self.cfg.reference_padding,
            "velocity": "source velocity plus central difference of terrain correction",
            "boundary_margin": self.env.cfg.terrain_boundary_margin,
        }
        result["perception"] = {
            "kind": "projected_depth_height_map",
            "height_convention": "ground_z-minus-map_origin_z",
            "map_channels": ["height", "known"],
            "camera": asdict(DepthCameraCfg(**self.env.cfg.depth_camera_profile)),
            "map": asdict(LocalMapCfg()),
            "update_period": self.env.cfg.scene.depth_camera.update_period,
            "depth_noise_std": self.env.cfg.depth_noise_std,
            "depth_dropout_probability": self.env.cfg.depth_dropout_probability,
            "query_pose": "capture-heading-frame xyz and xyzw heading; IMU plus short-term foot FK odometry",
            "imagined_observation": "requery existing camera map; no newly revealed terrain",
            "map_memory": "latest camera frame; no simulator-pose fusion",
            "query_distance_min_coverage": MIN_QUERY_COVERAGE,
            "query_distance_low_confidence": "attenuated",
        }
        return result

    def extra_metric_tags(self):
        return {
            **super().extra_metric_tags(),
            "perception_loss": "Perception/height_mse",
            "perception_rmse_m": "Perception/height_rmse_m",
            "perception_known_fraction": "Perception/known_fraction",
            "perception_grad_norm": "Loss/perception_grad_norm",
            "imagination_known_fraction": "Imagination/observed_map_fraction",
            "reference_ik_error_m": "Terrain/reference_ik_error_m",
            "reference_foot_clearance_m": "Terrain/reference_foot_clearance_m",
            "terrain_level_mean": "Terrain/level_mean",
            "camera_age_s": "Perception/camera_age_s",
            "odometry_error_m": "Perception/short_term_odometry_error_m",
        }

    def raw_reference(self, count=1):
        return self.algorithm.raw_references(
            self.bank, self.command.motion_indices, self.command.time_steps, count, self.command.reference_origin
        )[0]

    @torch.no_grad()
    def collect(self, steps):
        from whole_body_tracking.tasks.supermimic.mdp import tensor
        from whole_body_tracking.tasks.supermimic.terrain_mdp import current_terrain_ids

        from .mdp.geometry import quat_inv, rotate

        if self.obs is None:
            self.obs, _ = self.env.reset()
            self.history.push(self.obs["state"], self.obs["context"], self.raw_reference()[:, 0])
            self._odom_reset.fill_(True)
        rewards, failed, ended, tracking, joint_errors, odometry_errors, ages = [], [], [], [], [], [], []
        for _ in range(steps):
            remaining = self.command.motion_lengths[self.command.motion_indices] - self.command.time_steps - 1
            if "time_out" in self.env.termination_manager.active_terms:
                remaining = torch.minimum(remaining, self.env.max_episode_length - self.env.episode_length_buf)
            reference = self.raw_reference(self.cfg.future_frames + 1)
            query = self._odometry_update(
                self.obs["state"], tensor(self.env.scene["depth_camera"].frame), self._odom_reset
            )
            self._odom_reset.zero_()
            depth_map = self.obs["depth_map"].reshape(self.env.num_envs, 2, 15, 21)
            extras = {
                "depth_map": depth_map.to(torch.float16).clone(),
                "map_pose": self.obs["map_pose"].clone(),
                "query_pose": query.clone(),
                "terrain_id": current_terrain_ids(self.env).clone(),
                "reference_origin": self.command.reference_origin.clone(),
            }
            # GT pose is used ONLY to quantify the sensor-only odometry error.
            root = self.math.layout.unpack(self.obs["state"])[2]
            actual_delta = rotate(quat_inv(extras["map_pose"][:, 3:7]), root[:, :3] - extras["map_pose"][:, :3])
            odometry_errors.append((actual_delta - query[:, :3]).norm(dim=-1).mean())
            cache = self.env.supermimic_depth_cache
            ages.append(((self.env.common_step_counter - cache["step"]).float() * self.env.step_dt).mean())
            action = self.algorithm._collect_action(self.obs["state"], self.history.value, reference, depth_map, query)
            action = (action + self.cfg.action_noise * torch.randn_like(action)).clamp(-20, 20)
            self.obs, reward, terminated, truncated, _ = self.env.step(action)
            transition = dict(self.env.supermimic_transition, **extras)
            done = transition["terminated"] | transition["truncated"]
            self.motion_stats.update(
                transition["motion"],
                transition["terminated"],
                transition["truncated"],
                self.env.supermimic_tracking_metrics,
            )
            failed.append(transition["terminated"].sum())
            ended.append(done.sum())
            self.episodes.update(
                reward,
                transition["terminated"],
                transition["truncated"],
                self.env.supermimic_reward_terms,
                self.env.supermimic_tracking_metrics,
                self.env.supermimic_termination_reasons,
                remaining_steps=remaining,
            )
            tracking.append(
                torch.stack([self.env.supermimic_tracking_metrics[name].mean() for name in TRACKING_METRICS])
            )
            joint_errors.append(self.env.supermimic_tracking_metrics["error_joint_pos_rms"].square().mean().sqrt())
            self.replay.append(**transition)
            self.algorithm._observe_transition(transition)
            self.history.push(
                self.obs["state"], self.obs["context"], self.raw_reference()[:, 0], terminated | truncated
            )
            self._odom_reset.copy_(terminated | truncated)
            rewards.append(reward.mean())
            self.sim_steps += self.env.num_envs
        errors = dict(zip(TRACKING_METRICS, torch.stack(tracking).mean(0).cpu().tolist(), strict=True))
        self.collection_metrics = dict(
            failure_fraction=torch.stack(failed).sum().item() / (steps * self.env.num_envs),
            episodes_ended=torch.stack(ended).sum().item(),
            root_position_error=errors["error_anchor_pos"],
            joint_position_rmse=torch.stack(joint_errors).mean().item(),
            **{f"motion/{name}": value for name, value in errors.items()},
            **{f"motion/{name}": value for name, value in self.command.return_sampler.metrics().items()},
            **self.episodes.metrics(),
            terrain_level_mean=tensor(self.env.scene.terrain.terrain_levels).float().mean().item(),
            camera_age_s=torch.stack(ages).mean().item(),
            odometry_error_m=torch.stack(odometry_errors).mean().item(),
        )
        return torch.stack(rewards).mean().item()

    def export_checkpoint(self, path):
        from .depth_exporter import export_depth_checkpoint

        return export_depth_checkpoint(path)

    def export(self, path):
        # The validated multi-input ONNX bundle is written at each checkpoint.
        # Keep a portable actor-only PyTorch payload alongside it.
        torch.save(
            {
                "contract": self.contract,
                "config": asdict(self.cfg),
                "actor": self.algorithm.actor.state_dict(),
                "perception": self.algorithm.perception.state_dict(),
            },
            path,
        )
