"""Terrain-compatible motion resets and targets, separate from actor commands."""

import torch
from isaaclab.utils import configclass

from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_mul
from whole_body_tracking.supermimic.mdp.terrain import terrain_level_changes
from whole_body_tracking.supermimic.mdp.terrain_reference import TerrainReferenceAdapter

from . import mdp, terrain_mdp


class TerrainMotionCommand(mdp.SuperMimicMotionCommand):
    """Align each sampled clip to its tile, and use IK targets only for supervision.

    ``raw_reference`` is the actor command path. ``target_reference`` is the
    reset/reward/critic path. Single-frame targets are cached per environment,
    so termination, reward, and debug caches never repeat the same IK solve.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.reference_padding < 4:
            raise ValueError("Terrain references need four padding frames for smoothing and velocity differences")
        self.reference_origin = torch.zeros(self.num_envs, 7, device=self.device)
        self.reference_origin[:, 6] = 1
        self.reference_generation = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.terrain_adapter = None
        self._target_cache = torch.zeros(self.num_envs, self.reference_bank.layout.state_dim, device=self.device)
        self._target_cache_frame = torch.full_like(self.time_steps, -1)
        self._target_cache_motion = torch.full_like(self.motion_indices, -1)
        self._target_cache_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._terrain_episode_pending = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._terrain_episode_failed = torch.zeros_like(self._terrain_episode_pending)
        self._terrain_episode_completed = torch.zeros_like(self._terrain_episode_pending)
        self._terrain_episode_progress = torch.zeros(self.num_envs, device=self.device)
        self._terrain_episode_steps = torch.zeros_like(self.time_steps)
        self.terrain_target_metrics = {}

    def _ensure_adapter(self):
        if self.terrain_adapter is None:
            self.terrain_adapter = TerrainReferenceAdapter(
                mdp.tracking_math(self._env),
                terrain_mdp.terrain_map(self._env),
                iterations=self.cfg.terrain_ik_iterations,
                chunk_size=self.cfg.terrain_ik_chunk_size,
            )
        return self.terrain_adapter

    def _ids(self, motion, env_ids):
        if env_ids is None:
            if len(motion) != self.num_envs:
                raise ValueError("Subset reference requests must specify environment ids")
            return self._all_env_ids
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) != len(motion):
            raise ValueError("Reference motion and environment batches differ")
        return ids

    @torch.no_grad()
    def raw_reference(self, motion, frame, count, env_ids=None):
        ids = self._ids(motion, env_ids)
        reference, valid = self.reference_bank.frames(motion, frame, count)
        return self._ensure_adapter().align(reference, self.reference_origin[ids]), valid

    @torch.no_grad()
    def _compute_target(self, motion, frame, count, ids):
        padding = self.cfg.reference_padding
        raw, valid = self.raw_reference(motion, frame - padding, count + 2 * padding, ids)
        adapter = self._ensure_adapter()
        target = adapter.adapt(raw, terrain_mdp.current_terrain_ids(self._env)[ids], trim=padding)
        self.terrain_target_metrics = {name: value.detach().clone() for name, value in adapter.last_metrics.items()}
        return target, valid[:, padding:-padding]

    @torch.no_grad()
    def target_reference(self, motion, frame, count, env_ids=None):
        ids = self._ids(motion, env_ids)
        if count != 1:
            return self._compute_target(motion, frame, count, ids)
        invalid = (self._target_cache_frame[ids] != frame) | (self._target_cache_motion[ids] != motion)
        positions = invalid.nonzero().flatten()
        if len(positions):
            selected = ids[positions]
            target, valid = self._compute_target(motion[positions], frame[positions], 1, selected)
            self._target_cache[selected] = target[:, 0]
            self._target_cache_valid[selected] = valid[:, 0]
            self._target_cache_frame[selected] = frame[positions]
            self._target_cache_motion[selected] = motion[positions]
        return self._target_cache[ids, None], self._target_cache_valid[ids, None]

    def _refresh_motion_cache(self, env_ids=None):
        # MotionCommand invokes this during its constructor, before our buffers
        # or the environment command manager are ready.
        if not hasattr(self, "reference_origin"):
            return super()._refresh_motion_cache(env_ids)
        ids = self._all_env_ids if env_ids is None else env_ids
        if len(ids) == 0:
            return
        reference, _ = self.target_reference(self.motion_indices[ids], self.time_steps[ids], 1, ids)
        reference = reference[:, 0]
        q, dq, _, _ = self.reference_bank.layout.unpack(reference)
        bodies = mdp.tracking_math(self._env).bodies(reference)
        n = self.reference_bank.layout.action_dim
        self._cached_joint_pos[ids] = q[..., :n]
        self._cached_joint_vel[ids] = dq[..., :n]
        self._cached_body_pos_w[ids] = bodies[..., :3] + self._env_origins[ids, None]
        self._cached_body_quat_w[ids] = bodies[..., 3:7]
        self._cached_body_lin_vel_w[ids] = bodies[..., 7:10]
        self._cached_body_ang_vel_w[ids] = bodies[..., 10:13]

    @torch.no_grad()
    def _resample_normal_command(self, env_ids):
        # Record the raw NPZ origin before any target adaptation. A random frame
        # late in a long clip still starts in the tile's central spawn platform.
        original, _ = self.reference_bank.frames(self.motion_indices[env_ids], self.time_steps[env_ids], 1)
        self.reference_origin[env_ids] = self.reference_bank.layout.unpack(original[:, 0])[2][:, :7]
        self.reference_generation[env_ids] += 1
        self._target_cache_frame[env_ids] = -1
        reference, _ = self.target_reference(self.motion_indices[env_ids], self.time_steps[env_ids], 1, env_ids)
        q, dq, root, _ = self.reference_bank.layout.unpack(reference[:, 0])
        q, dq, root = q.clone(), dq.clone(), root.clone()
        if not self.cfg.play_mode:

            def noise(ranges, keys):
                bounds = q.new_tensor([ranges.get(key, (0.0, 0.0)) for key in keys])
                return bounds[:, 0] + torch.rand(len(env_ids), len(keys), device=q.device) * (
                    bounds[:, 1] - bounds[:, 0]
                )

            root[:, :3] += noise(self.cfg.pose_range, ("x", "y", "z"))
            root[:, 3:7] = quat_mul(quat_exp(noise(self.cfg.pose_range, ("roll", "pitch", "yaw"))), root[:, 3:7])
            root[:, 7:] += noise(self.cfg.velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"))
            active = self.reference_bank.layout.action_dim
            q[:, :active] += torch.empty_like(q[:, :active]).uniform_(*self.cfg.joint_position_range)
            mdp.reset_calibration(self._env, env_ids)
        limits = mdp.tensor(
            self.robot.data.joint_pos_limits if self.cfg.reset_hard_limits else self.robot.data.soft_joint_pos_limits
        )[env_ids]
        q = q.clamp(limits[..., 0], limits[..., 1])
        root = self.reference_bank.kinematics.root_to_com(root)
        root[:, :3] += self._env_origins[env_ids]
        self.robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)
        self._refresh_motion_cache(env_ids)

    def record_terrain_episode(self, next_state, reasons, terminated, truncated):
        """Capture old-episode labels before managers clear buffers or move origins."""
        ended = terminated | truncated
        root = self.reference_bank.layout.unpack(next_state)[2]
        self._terrain_episode_pending.copy_(ended)
        self._terrain_episode_failed.copy_(terminated)
        self._terrain_episode_completed.copy_(truncated & ~terminated)
        self._terrain_episode_progress.copy_(root[:, :2].norm(dim=-1))
        self._terrain_episode_steps.copy_(self._env.episode_length_buf)

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if len(ids) == 0:
            return
        if self.cfg.terrain_curriculum and not self.cfg.play_mode:
            active = ids[self._terrain_episode_pending[ids]]
            if len(active):
                up, down = terrain_level_changes(
                    self._terrain_episode_failed[active],
                    self._terrain_episode_completed[active],
                    self._terrain_episode_progress[active],
                    self._terrain_episode_steps[active],
                    min_progress=self.cfg.terrain_curriculum_progress,
                )
                terrain = self._env.scene.terrain
                # Lab's API updates the tile level and its origin together.
                terrain.update_env_origins(active, up, down)
                mdp.tensor(self._env.scene.env_origins)[active] = terrain.env_origins[active]
                self._env_origins[active] = terrain.env_origins[active]
        self._terrain_episode_pending[ids] = False
        self._target_cache_frame[ids] = -1
        super()._resample_command(ids)


@configclass
class TerrainMotionCommandCfg(mdp.SuperMimicMotionCommandCfg):
    class_type: type = TerrainMotionCommand
    reference_padding: int = 4
    terrain_ik_iterations: int = 12
    terrain_ik_chunk_size: int = 512
    terrain_curriculum: bool = True
    terrain_curriculum_progress: float = 0.8
