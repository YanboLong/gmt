"""New task variants using the existing GMT logging, checkpoint and export lifecycle."""

import json
from copy import deepcopy

from .depth_runner import EXTRA_FIELDS, DepthSuperMimicRunner
from .gmt_algorithm import GmtDepthSuperMimic, GmtSuperMimic
from .gmt_contract import nominal_robot_contract
from .gmt_replay import GmtReplayBuffer
from .protocol import GMT_DEPTH_TASK, GMT_FLAT_TASK
from .runner import SuperMimicRunner, robot_contract


def gmt_robot_contract(env):
    from whole_body_tracking.robots.a3u import BODY_ORDER

    result = robot_contract(env)
    result.update(
        protocol="supermimic_gmt_v1",
        nominal_robot=nominal_robot_contract(env, BODY_ORDER),
        root_body="pelvis_link",
        tracking_anchor="torso_Link",
        task=GMT_DEPTH_TASK if hasattr(env.cfg, "depth_camera_profile") else GMT_FLAT_TASK,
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
            "version": 1,
            "size": 121,
            "fields": [
                "contact_mu",
                "joint_target_offset29",
                "torso_com3",
                "log_mass30",
                "log_armature29",
                "log_joint_friction29",
            ],
            "mass_body_names": list(BODY_ORDER),
            "joint_names": list(env.scene["robot"].joint_names),
        },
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
        sections = {
            "contact_friction": (0, 1),
            "joint_offset": (1, 30),
            "torso_com": (30, 33),
            "log_mass": (33, 63),
            "log_armature": (63, 92),
            "log_joint_friction": (92, 121),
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
        return result

    def make_replay(self):
        return GmtReplayBuffer(
            self.cfg.replay_steps,
            self.env.num_envs,
            self.env.device if self.cfg.replay_device in {"gpu", "cuda"} else self.cfg.replay_device,
            extra_fields=EXTRA_FIELDS if hasattr(self.env.cfg, "depth_camera_profile") else (),
        )


class GmtSuperMimicRunner(GmtRunnerMixin, SuperMimicRunner):
    def make_algorithm(self):
        return GmtSuperMimic(self.math, self.cfg, **push_options(self.env))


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
