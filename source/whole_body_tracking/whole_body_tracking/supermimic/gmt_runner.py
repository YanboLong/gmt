"""New task variants using the existing GMT logging, checkpoint and export lifecycle."""

import json
from copy import deepcopy
from dataclasses import asdict

import torch

from .depth_runner import EXTRA_FIELDS, DepthSuperMimicRunner
from .learning.gmt_algorithm import GmtDepthSuperMimic, GmtSuperMimic
from .protocol import nominal_robot_contract
from .learning.gmt_replay import GmtReplayBuffer
from .protocol import GMT_DEPTH_TASK, GMT_FALL_RECOVERY_TASK, GMT_FLAT_TASK
from .runner import SuperMimicRunner, robot_contract


def gmt_robot_contract(env):
    from whole_body_tracking.tasks.supermimic.gmt_mdp import mass_body_names

    bodies = mass_body_names(env)
    layout = env.supermimic_math.layout
    joints = env.scene["robot"].joint_names
    task = GMT_FLAT_TASK
    if hasattr(env.cfg, "depth_camera_profile"):
        task = GMT_DEPTH_TASK
    elif getattr(env.cfg, "fall_recovery", False):
        task = GMT_FALL_RECOVERY_TASK
    result = robot_contract(env)
    result.update(
        joint_names=list(joints[:layout.action_dim]),
        protocol="supermimic_gmt_v1",
        nominal_robot=nominal_robot_contract(env, bodies),
        root_body="pelvis_link",
        tracking_anchor="torso_Link",
        task=task,
        observation_order=[
            "q_absolute",
            "dq_times_0.05",
            "projected_gravity",
            "pelvis_angular_velocity",
            "previous_action",
        ],
        reference_order=["q_absolute", "dq", "reference_torso_orientation_relative_to_current_robot_torso_6d"],
        reference_window="t..t+K-1",
        rotation_6d="row-interleaved first two rotation-matrix columns",
        observation_dim=93,
        goal_frame_dim=64,
        motion_token={"kind": "FSQ", "tokens": 2, "dimensions": 20, "levels": 9},
        context_schema={
            "version": 2 if layout.joints == 33 else 1,
            "size": layout.context_dim,
            "fields": [
                "contact_mu",
                "joint_target_offset29",
                "torso_com3",
                f"log_mass{layout.mass_bodies}",
                f"log_armature{layout.joints}",
                f"log_joint_friction{layout.joints}",
            ],
            "mass_body_names": list(bodies),
            "joint_names": list(joints),
        },
    )
    if getattr(env.cfg, "passive_foot", False):
        result.update(
            passive_foot=True,
            sim_joint_names=list(joints),
            fall_recovery=getattr(env.cfg, "fall_recovery", False),
        )
    return result


def push_options(env):
    return dict(
        push_enabled=env.cfg.push_enabled, push_interval_s=env.cfg.push_interval_s, push_velocity=env.cfg.push_velocity
    )


class GmtRunnerMixin:
    def __init__(self, env, cfg, log_dir):
        super().__init__(env, cfg, log_dir)
        from whole_body_tracking.tasks.supermimic.gmt_mdp import sim_context

        context = sim_context(env).detach()
        layout = self.math.layout
        sections = {
            "contact_friction": (0, 1),
            "joint_offset": (1, 30),
            "torso_com": (30, 33),
            "log_mass": (layout.context_mass.start, layout.context_mass.stop),
            "log_armature": (layout.context_armature.start, layout.context_armature.stop),
            "log_joint_friction": (layout.context_joint_friction.start, layout.context_joint_friction.stop),
        }
        report = {
            "context_dim": context.shape[-1],
            "static_context_storage": "once per environment in replay",
            "physics_readback_max_abs_error": getattr(env, "gmt_dynamics_readback_error", {}),
            "physics": self.contract["physics"],
            "ranges_observed_at_startup": {
                name: [float(context[:, a:b].min()), float(context[:, a:b].max())] for name, (a, b) in sections.items()
            },
        }
        self.directory.joinpath("dynamics_validation.json").write_text(json.dumps(report, indent=2) + "\n")

    def make_contract(self):
        result = super().make_contract()
        result.update(gmt_robot_contract(self.env))
        if self.math.sonic_rewards is not None:
            result["reward_configuration"] = self.math.sonic_rewards.contract()
            result["reward_configuration"]["max_step_reward"] = self.math.max_step_reward
        friction = self.env.cfg.events.friction
        physics = self.env.cfg.sim.physics
        solver = physics.solver_cfg
        result["domain_randomization"] = dict(
            dynamics_enabled=self.env.cfg.dynamics_randomization,
            dynamics=deepcopy(self.env.cfg.gmt_dynamics),
            **push_options(self.env),
            contact_material=(
                {
                    key: deepcopy(friction.params[key])
                    for key in ("static_friction_range", "dynamic_friction_range", "restitution_range", "num_buckets")
                }
                if friction is not None
                else None
            ),
            calibration_enabled=not self.command.cfg.play_mode,
            com_enabled=self.env.cfg.events.calibration_com is not None,
            joint_target_offset=[-0.01, 0.01],
            torso_com_half_width=[0.025, 0.05, 0.05],
            static_sampling="startup",
            joint_offset_sampling="each episode reset",
            push_semantics="world-frame root-link velocity increment after action, before physics; replay countdown",
        )
        result["physics"] = dict(
            backend=type(physics).__module__ + "." + type(physics).__qualname__,
            solver=type(solver).__module__ + "." + type(solver).__qualname__,
            use_mujoco_contacts=solver.use_mujoco_contacts,
            control_dt=self.env.step_dt,
            simulation_dt=self.env.cfg.sim.dt,
            decimation=self.env.cfg.decimation,
            solver_substeps=physics.num_substeps,
            terrain_collision=getattr(self.env.scene.terrain, "gmt_collision_representation", "plane"),
        )
        if getattr(self.env.cfg, "passive_foot", False):
            result["sampling_numerical_safety"] = self.env.cfg.sampler_numerical_safety
            result["upstream_commits"] = ["6a9ba33"]
        if getattr(self.env.cfg, "fall_recovery", False):
            result["recovery"] = asdict(self.math.recovery)
            result["upstream_commits"] = ["536f18d", "6a9ba33"]
        return result

    def make_replay(self):
        fields = EXTRA_FIELDS if hasattr(self.env.cfg, "depth_camera_profile") else ()
        if getattr(self.env.cfg, "passive_foot", False):
            fields = (*fields, "physics_valid")
        if getattr(self.env.cfg, "fall_recovery", False):
            fields = (*fields, "recovering", "episode_step")
        return GmtReplayBuffer(
            self.cfg.replay_steps,
            self.env.num_envs,
            self.env.device if self.cfg.replay_device in {"gpu", "cuda"} else self.cfg.replay_device,
            extra_fields=fields,
            layout=self.math.layout,
        )


class GmtSuperMimicRunner(GmtRunnerMixin, SuperMimicRunner):
    def make_algorithm(self):
        return GmtSuperMimic(self.math, self.cfg, **push_options(self.env))

    def extra_metric_tags(self):
        tags = super().extra_metric_tags()
        if not getattr(self.env.cfg, "passive_foot", False):
            return tags
        tags.update(
            {
                "physics_invalid_steps": "Train/physics_invalid_steps",
                "termination/physics_invalid": "Episode_Termination/physics_invalid",
                **{
                    f"motion/{name}": f"Metrics/motion/{name}"
                    for name in (
                        "sampling_safety_nonfinite_returns",
                        "sampling_safety_return_clamps",
                        "sampling_safety_history_repairs",
                        "sampling_safety_logit_clamped_bins",
                    )
                },
            }
        )
        if getattr(self.env.cfg, "fall_recovery", False):
            tags.update(
                {
                    "motion/mpjpe_recovery": "Metrics/motion/mpjpe_recovery",
                    "recovery_survival_time": "Train/recovery_survival_time",
                    "recovery_steps": "Train/recovery_sample_count",
                    "recovery_episodes_ended": "Train/recovery_episodes_ended",
                    **{
                        f"termination/{name}": f"Episode_Termination/{name}"
                        for name in ("recovery_height", "recovery_tilt")
                    },
                }
            )
        return tags

    def record_transition_metrics(self, transition):
        if "physics_valid" not in transition:
            return
        valid = transition["physics_valid"]
        self._recovery_collection[4].add_((~valid).sum())
        if "recovering" not in transition:
            return
        recovered_sample = transition["recovering"] & valid
        ended = transition["recovering"] & (transition["terminated"] | transition["truncated"])
        values = torch.stack(
            (
                (self.env.supermimic_tracking_metrics["mpjpe"] * recovered_sample).sum(),
                recovered_sample.sum(),
                ((transition["episode_step"] + 1) * ended).sum() * self.env.step_dt,
                ended.sum(),
            )
        )
        self._recovery_collection[:4].add_(values)

    def collect(self, steps):
        self._recovery_collection = torch.zeros(5, device=self.env.device)
        result = super().collect(steps)
        if getattr(self.env.cfg, "passive_foot", False):
            error, count, survival, ended, invalid = self._recovery_collection.tolist()
            self.collection_metrics["physics_invalid_steps"] = invalid
        if getattr(self.env.cfg, "fall_recovery", False):
            self.collection_metrics.update(
                recovery_steps=count,
                recovery_episodes_ended=ended,
            )
            if count:
                self.collection_metrics["motion/mpjpe_recovery"] = error / count
            if ended:
                self.collection_metrics["recovery_survival_time"] = survival / ended
        return result


class GmtDepthSuperMimicRunner(GmtRunnerMixin, DepthSuperMimicRunner):
    def make_algorithm(self):
        from whole_body_tracking.tasks.supermimic.terrain_mdp import terrain_map

        if self.cfg.reference_padding != self.command.cfg.reference_padding:
            raise ValueError("agent.reference_padding and env.commands.motion.reference_padding must match")
        algorithm = GmtDepthSuperMimic(
            self.math,
            self.cfg,
            terrain_map(self.env),
            boundary_margin=self.env.cfg.terrain_boundary_margin,
            **push_options(self.env),
        )
        algorithm.adapter = self.command._ensure_adapter()
        return algorithm
