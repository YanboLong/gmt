"""Isaac Lab adapter. Reward capture runs after physics and before same-step reset."""

from math import ceil, isfinite

import torch
from isaaclab.envs.mdp.events import randomize_rigid_body_material
from isaaclab.utils import configclass

from whole_body_tracking.supermimic.mdp.geometry import quat_exp, quat_mul
from whole_body_tracking.supermimic.mdp.kinematics import A3UKinematics
from whole_body_tracking.supermimic.mdp.reference import ReferenceBank, motion_velocity_modes
from whole_body_tracking.supermimic.learning.sampling import HierarchicalSampler, ReturnSampler
from whole_body_tracking.supermimic.task_config.sampling import HierarchicalSamplingCfg
from whole_body_tracking.supermimic.mdp.state import StateLayout, TrackingMath
from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg


def tensor(value):
    return value.torch if hasattr(value, "torch") else value


def tracking_math(env):
    if getattr(getattr(env, "cfg", None), "gmt_variant", False):
        from . import gmt_mdp

        return gmt_mdp.tracking_math(env)
    if not hasattr(env, "supermimic_math"):
        robot = env.scene["robot"]
        cmd = env.command_manager.get_term("motion")
        limits = tensor(robot.data.soft_joint_pos_limits)[0]
        layout, kinematics = cmd.reference_bank.layout, cmd.reference_bank.kinematics
        env.supermimic_math = TrackingMath(
            layout,
            tensor(robot.data.default_joint_pos)[0],
            limits[:, 0],
            limits[:, 1],
            dt=env.step_dt,
            kinematics=kinematics,
            reward_body_velocity=env.cfg.reward_body_velocity,
            mdp_cfg=getattr(env.cfg, "mdp", None),
        )
    return env.supermimic_math


def sim_context(env):
    if not hasattr(env, "supermimic_context"):
        math = tracking_math(env)
        env.supermimic_context = torch.zeros(env.num_envs, math.layout.context_dim, device=env.device)
        env.supermimic_context[:, 0] = 1.0
    return env.supermimic_context


def state_observation(env):
    robot = env.scene["robot"]
    pose = tensor(robot.data.root_link_pose_w)
    velocity = tensor(robot.data.root_link_vel_w)
    root = torch.cat((pose[:, :3] - tensor(env.scene.env_origins), pose[:, 3:7], velocity), -1)
    return tracking_math(env).layout.pack(
        tensor(robot.data.joint_pos), tensor(robot.data.joint_vel), root, env.action_manager.action
    )


def next_reference(env):
    cmd = env.command_manager.get_term("motion")
    reference, _ = cmd.reference_bank.frames(cmd.motion_indices, cmd.time_steps + 1, 1)
    return reference[:, 0]


def fallen(env):
    if getattr(getattr(env, "cfg", None), "passive_foot", False):
        from .passive_mdp import finite_step_data

        return finite_step_data(env, tracking_math(env))["fallen"]
    return tracking_math(env).terminated(state_observation(env), next_reference(env))


def clip_end(env):
    cmd = env.command_manager.get_term("motion")
    return cmd.time_steps + 1 >= cmd.motion_lengths[cmd.motion_indices] - 1


def capture_reward(env):
    """The returned reward is dt-compensated because RewardManager multiplies by dt."""
    if getattr(getattr(env, "cfg", None), "passive_foot", False):
        from .passive_mdp import capture_finite_transition, finite_step_data

        math = tracking_math(env)
        return capture_finite_transition(env, math, finite_step_data(env, math))
    start = env.supermimic_transition
    next_state = state_observation(env).clone()
    action = env.action_manager.action.clone()
    math, reference = tracking_math(env), next_reference(env)
    diagnostics = {}
    terms = math.reward_terms(start["state"], action, next_state, reference, start["context"], diagnostics=diagnostics)
    env.supermimic_tracking_metrics = {name: value.detach().clone() for name, value in diagnostics.items()}
    # Capture flags before automatic reset; manager buffers may change later.
    reasons = {name: env.termination_manager.get_term(name).clone() for name in env.termination_manager.active_terms}
    if "fallen" in reasons:
        height, tilt = math.termination_components(next_state, reference)
        reasons.update(
            root_height=reasons["fallen"] & height, root_tilt=reasons["fallen"] & tilt
        )
    env.supermimic_termination_reasons = reasons
    reward = sum(terms.values())
    env.supermimic_reward_terms = {name: value.detach().clone() for name, value in terms.items()}
    start.update(
        next_state=next_state,
        action=action,
        reward=reward.clone(),
        terminated=env.termination_manager.terminated.clone(),
        truncated=env.termination_manager.time_outs.clone(),
    )
    env.command_manager.get_term("motion").record_return(reward)
    return reward / env.step_dt


class RecordedFriction(randomize_rigid_body_material):
    """One coefficient per robot, recorded from the exact value written to its shapes."""

    def __call__(
        self,
        env,
        env_ids,
        static_friction_range,
        dynamic_friction_range,
        restitution_range,
        num_buckets,
        asset_cfg,
        make_consistent=False,
    ):
        import warp as wp

        super().__call__(
            env,
            env_ids,
            static_friction_range,
            dynamic_friction_range,
            restitution_range,
            num_buckets,
            asset_cfg,
            make_consistent,
        )
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device).long()
        impl = self._impl
        if hasattr(impl, "_friction_binding"):
            values = wp.to_torch(impl._friction_binding)
            mu = values[ids, 0].clone()
            values[ids] = mu[:, None]
            impl._newton_manager.add_model_change(impl._notify_shape_properties)
            set_newton_ground_friction(impl._newton_manager, dynamic_friction_range[0])
        elif hasattr(self.asset, "root_view"):
            # Isaac Sim PhysX uses CPU material buffers and a bounded set of buckets.
            values = wp.to_torch(self.asset.root_view.get_material_properties()).clone()
            cpu_ids = ids.cpu().int()
            mu = values[cpu_ids, 0, 0].clone()
            values[cpu_ids, :, 0] = mu[:, None]
            values[cpu_ids, :, 1] = mu[:, None]
            values[cpu_ids, :, 2] = 0
            self.asset.root_view.set_material_properties(wp.from_torch(values), wp.from_torch(cpu_ids))
            mu = mu.to(env.device)
        else:
            raise NotImplementedError("SuperMimic context recording supports Newton MJWarp and Isaac Sim PhysX")
        sim_context(env)[ids, 0] = mu


def set_newton_ground_friction(manager, friction):
    """MuJoCo combines equal-priority geom friction with max, not PhysX multiply."""
    import warp as wp
    from newton import ModelFlags

    model = manager.get_model()
    mu = wp.to_torch(model.shape_material_mu)
    mu[wp.to_torch(model.shape_body) < 0] = friction
    manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def calibration_and_com(env, env_ids):
    robot = env.scene["robot"]
    math = tracking_math(env)
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.to(env.device).long()
    reset_calibration(env, ids)
    context = sim_context(env)
    body_ids = torch.tensor([robot.body_names.index("torso_Link")], device=env.device, dtype=torch.int32)
    if not hasattr(env, "supermimic_nominal_com"):
        env.supermimic_nominal_com = tensor(robot.data.body_com_pose_b).clone()
    com_offset = (2 * torch.rand(len(ids), 3, device=env.device) - 1) * torch.tensor(
        [0.025, 0.05, 0.05], device=env.device
    )
    com = env.supermimic_nominal_com[ids[:, None], body_ids].clone()
    com[..., :3] += com_offset[:, None]
    if "newton" in env.sim.physics_manager.__name__.lower():
        com = com[..., :3]
    robot.set_coms_index(coms=com, body_ids=body_ids, env_ids=ids.to(torch.int32))
    context[ids, -3:] = com_offset


def reset_calibration(env, ids):
    """vibed resamples encoder/setpoint offsets each episode, with fixed friction/COM."""
    if getattr(getattr(env, "cfg", None), "gmt_variant", False):
        from . import gmt_mdp

        return gmt_mdp.reset_calibration(env, ids)
    math = tracking_math(env)
    n = math.layout.action_dim
    offset = torch.empty(len(ids), n, device=env.device).uniform_(-0.01, 0.01)
    tensor(env.scene["robot"].data.default_joint_pos)[ids, :n] = math.default_q[:n] + offset
    env.action_manager.get_term("joint_pos")._offset[ids] = math.default_q[:n] + offset
    sim_context(env)[ids, 1 : 1 + n] = offset


class SuperMimicMotionCommand(MotionCommand):
    """Reuse GMT named NPZ loading/reset writes, replace SONIC sampling and timing."""

    def __init__(self, cfg, env):
        if cfg.spawn_ground_clearance != 0:
            raise ValueError("SuperMimic resets do not add an unrecorded ground-clearance lift")
        super().__init__(cfg, env)
        fps = 1 / env.step_dt
        if any(abs(loader.fps - fps) > 1e-3 for loader in self.motion_loaders):
            raise ValueError(f"SuperMimic requires motion data resampled to {fps:g} Hz")
        if (self.motion_lengths < 2).any():
            raise ValueError("Each motion needs at least two frames")
        if not isfinite(cfg.reset_min_remaining_s) or cfg.reset_min_remaining_s < 0:
            raise ValueError("reset_min_remaining_s must be finite and nonnegative")
        sampling_options = dict(
            min_remaining_steps=max(1, ceil(cfg.reset_min_remaining_s * fps)),
            numerical_safety=getattr(getattr(env, "cfg", None), "sampler_numerical_safety", False),
        )
        if cfg.sampling is None:
            self.return_sampler = ReturnSampler(self.motion_lengths, fps, **sampling_options)
        else:
            self.return_sampler = HierarchicalSampler(
                self.motion_lengths, fps, cfg=cfg.sampling,
                motion_weights=self.motion_sample_weights, **sampling_options,
            )
            self._init_sampling_accumulators()
        layout, kinematics = self._reference_layout_and_kinematics()
        self.reference_bank = ReferenceBank(
            self.motion_tensors,
            self.motion_offsets,
            self.motion_lengths,
            layout,
            kinematics,
            motion_velocity_modes(self.motion_files, cfg.reference_velocity),
        )
        modes = self.reference_bank.velocity_modes
        print(f"[SuperMimic] NPZ velocity convention: link={modes.count('link')}, COM={modes.count('com')}")
        self.fresh_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.evaluation_motion_ids = torch.arange(self.num_envs, device=self.device) % self.num_motions
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.discounted_return = torch.zeros(self.num_envs, device=self.device)
        self.start_bin = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.return_lengths = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _init_sampling_accumulators(self):
        # An episode can cross only this many fixed-duration bins, even when a
        # library contains hours-long clips. Avoid envs x longest-clip buffers.
        terminations = getattr(getattr(self._env, "cfg", None), "terminations", None)
        self._sampling_episode_limit = self.max_episode_steps
        if terminations is not None and getattr(terminations, "time_out", None) is None:
            # Explicit no-timeout training can traverse the entire clip. Its
            # survival denominator and storage must use that actual horizon.
            self._sampling_episode_limit = int(self.motion_lengths.max()) - 1
        slots = ceil(self._sampling_episode_limit / self.return_sampler.bin_steps) + 2
        self._sampler_bin_slots = torch.arange(slots, device=self.device)
        self._sampler_bin_error_sum = torch.zeros(self.num_envs, slots, device=self.device)
        self._sampler_bin_steps = torch.zeros_like(self._sampler_bin_error_sum)

    def _reference_layout_and_kinematics(self):
        if getattr(self._env.cfg, "passive_foot", False):
            from whole_body_tracking.supermimic.mdp.passive_kinematics import PassiveA3UKinematics
            from whole_body_tracking.supermimic.mdp.state import PassiveStateLayout

            layout = PassiveStateLayout(len(self.robot.joint_names), len(self.cfg.body_names))
            if getattr(self._env.cfg, "gmt_variant", False):
                from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout

                layout = GmtStateLayout(layout.joints, layout.bodies, active_joints=29, mass_bodies=34)
            return layout, PassiveA3UKinematics(self.robot.joint_names, self.cfg.body_names)
        return (
            StateLayout(len(self.robot.joint_names), len(self.cfg.body_names)),
            A3UKinematics(self.robot.joint_names, self.cfg.body_names),
        )

    def _update_metrics(self):
        # Runner logs pre-reset diagnostics from capture_reward. Calling the parent's
        # method here would use a different reference frame and update its PPO sampler.
        pass

    def _resample_normal_command(self, env_ids):
        """Reference-state initialization with explicit link-to-COM velocity conversion."""
        self._refresh_motion_cache(env_ids)
        reference, _ = self.reference_bank.frames(self.motion_indices[env_ids], self.time_steps[env_ids], 1)
        q, dq, root, _ = self.reference_bank.layout.unpack(reference[:, 0])
        q, root = q.clone(), root.clone()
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
            reset_calibration(self._env, env_ids)
        limits = tensor(
            self.robot.data.joint_pos_limits if self.cfg.reset_hard_limits else self.robot.data.soft_joint_pos_limits
        )[env_ids]
        q = q.clamp(limits[..., 0], limits[..., 1])
        root = self.reference_bank.kinematics.root_to_com(root)
        root[:, :3] += self._env_origins[env_ids]
        self.robot.write_joint_state_to_sim(q, dq, env_ids=env_ids)
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)

    def record_return(self, reward):
        if self.cfg.play_mode:
            return
        self.episode_return += reward
        self.discounted_return += self.return_sampler.gamma**self.return_lengths * reward
        self.failed.copy_(self._env.termination_manager.terminated)
        if isinstance(self.return_sampler, HierarchicalSampler):
            # Both flat and terrain capture these BEFORE automatic reset. In
            # particular, terrain may move its origin before _flush_returns.
            transition = self._env.supermimic_transition
            self.failed.copy_(transition["terminated"])
            diagnostics = self._env.supermimic_tracking_metrics
            cfg = self.cfg.sampling
            error = diagnostics["error_body_pos"] + cfg.tracking_anchor_z_weight * diagnostics["error_anchor_z"]
            valid = torch.isfinite(error)
            if "physics_valid" in transition:
                valid &= transition["physics_valid"]
            # Match Sonic's per-frame warmup gate, including episodes which
            # straddle the boundary: no cold-start errors enter their EMA.
            valid &= not self.return_sampler.in_warmup
            error = torch.nan_to_num(error, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, cfg.tracking_error_clip)
            # Attribute a transition to its SOURCE frame, including the final
            # step at a bin boundary. The target frame is source + 1.
            bins = self.return_sampler.bins(transition["motion"], transition["frame"])
            slots = bins - self.start_bin
            rows = self._all_env_ids
            self._sampler_bin_error_sum[rows, slots] += error * valid
            self._sampler_bin_steps[rows, slots] += valid.float()
        self.return_lengths += 1

    def _flush_returns(self, ids):
        if self.cfg.play_mode:
            return
        lengths = self.return_lengths[ids]
        if not lengths.numel() or not lengths.any():
            return
        ids = ids[lengths > 0]
        lengths = self.return_lengths[ids]
        gamma = self.return_sampler.gamma
        boot = torch.where(self.failed[ids], 0.0, gamma**lengths * (self.episode_return[ids] / lengths) / (1 - gamma))
        max_reward = self._env.supermimic_math.max_step_reward
        normalized = (self.discounted_return[ids] + boot) / (max_reward / (1 - gamma))
        if isinstance(self.return_sampler, HierarchicalSampler):
            motions = self.motion_indices[ids]
            # Padding has zero counts; clamp its IDs to the same motion so
            # scatter operations never cross into another clip's statistics.
            bin_ids = torch.minimum(
                self.start_bin[ids, None] + self._sampler_bin_slots,
                (self.return_sampler.offsets[motions + 1] - 1)[:, None],
            )
            self.return_sampler.update_episodes(
                motions, self.start_time_steps[ids], lengths, self.failed[ids], normalized,
                bin_ids, self._sampler_bin_error_sum[ids], self._sampler_bin_steps[ids],
                self._sampling_episode_limit,
            )
            self._sampler_bin_error_sum[ids] = 0
            self._sampler_bin_steps[ids] = 0
        else:
            self.return_sampler.update(self.start_bin[ids], normalized)
        self.return_lengths[ids] = 0
        self.episode_return[ids] = 0
        self.discounted_return[ids] = 0
        self.failed[ids] = False

    def _resample_command(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        self._flush_returns(ids)
        if self.cfg.evaluation:
            self.motion_indices[ids] = self.evaluation_motion_ids[ids]
            self.time_steps[ids] = 0
        elif self.cfg.play_mode:
            self.motion_indices[ids] = (ids + self._global_sim_step) % self.num_motions
            self.time_steps[ids] = 0
        else:
            motion, frame = self.return_sampler.sample(len(ids))
            self.motion_indices[ids], self.time_steps[ids] = motion, frame
            self.start_bin[ids] = self.return_sampler.bins(motion, frame)
        self.start_time_steps[ids] = self.time_steps[ids]
        self._episode_start_frames[ids] = self.time_steps[ids]
        self._resample_normal_command(ids)
        self.fresh_reset[ids] = True

    def _update_command(self):
        self._global_sim_step += 1
        if isinstance(getattr(self, "return_sampler", None), HierarchicalSampler) and not self.cfg.play_mode:
            self.return_sampler.advance()
        # ManagerBasedRLEnv computes command after resetting ended environments.
        self.time_steps += (~self.fresh_reset).long()
        self.fresh_reset.zero_()
        self._refresh_motion_cache()


@configclass
class SuperMimicMotionCommandCfg(MotionCommandCfg):
    class_type: type = SuperMimicMotionCommand
    reset_hard_limits: bool = True
    evaluation: bool = False
    reference_velocity: str = "auto"
    # Only constrain reset starts; the policy still tracks the actual clip tail.
    reset_min_remaining_s: float = 1.0
    # None preserves the original SuperMimic return sampler. GMT tasks opt in.
    sampling: HierarchicalSamplingCfg | None = None
