"""GMT actor protocols and recorded randomization on the shared passive A3U asset."""

from copy import deepcopy

from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from whole_body_tracking.supermimic.gmt_randomization import DEFAULT_DYNAMICS_RANGES, push_interval_steps
from whole_body_tracking.tasks.tracking.presets import TrackingPhysicsCfg, a3u_passive_physics

from . import gmt_mdp, passive_mdp, recovery_mdp
from .env_cfg import A3USuperMimicEnvCfg
from .terrain_env_cfg import A3USuperMimicTerrainEnvCfg


def _newton_physics():
    return a3u_passive_physics()


@configclass
class GmtSuperMimicPhysicsCfg(TrackingPhysicsCfg):
    newton_mjwarp = _newton_physics()
    default = newton_mjwarp


def configure_gmt_variant(cfg):
    """Update only the independent config instance created for a new task ID."""
    cfg.sim.physics = GmtSuperMimicPhysicsCfg()
    cfg.sim.dt, cfg.decimation = 0.001, 20
    cfg.sim.render_interval = cfg.decimation
    cfg.commands.motion.anchor_body_name = "torso_Link"
    cfg.observations.state.value.func = gmt_mdp.state_observation
    cfg.observations.context.value.func = gmt_mdp.sim_context
    cfg.events.friction.func = gmt_mdp.RecordedFriction
    cfg.events.calibration_com.func = gmt_mdp.calibration_and_com
    cfg.events.recorded_dynamics = EventTermCfg(func=gmt_mdp.recorded_dynamics, mode="startup")
    cfg.events.push_countdown = EventTermCfg(func=gmt_mdp.reset_push, mode="reset")
    push_interval_steps(cfg.sim.dt * cfg.decimation, cfg.push_interval_s)
    if len(cfg.push_velocity) != 6 or any(value < 0 for value in cfg.push_velocity):
        raise ValueError("push_velocity must contain six nonnegative world-frame half-widths")


@configclass
class A3UGmtSuperMimicEnvCfg(A3USuperMimicEnvCfg):
    sonic_rewards: bool = True
    gmt_variant: bool = True
    passive_foot: bool = True
    fall_recovery: bool = False
    sampler_numerical_safety: bool = True
    dynamics_randomization: bool = True
    gmt_dynamics: dict = deepcopy(DEFAULT_DYNAMICS_RANGES)
    push_enabled: bool = True
    push_interval_s: tuple[float, float] = (3.0, 5.0)
    push_velocity: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)

    def __post_init__(self):
        super().__post_init__()
        configure_gmt_variant(self)
        from whole_body_tracking.robots.a3u import JOINT_ORDER
        from whole_body_tracking.robots.a3u_passive import A3U_PASSIVE_CFG

        self.scene.robot = A3U_PASSIVE_CFG.replace(prim_path=self.scene.robot.prim_path)
        self.actions.joint_pos.joint_names = list(JOINT_ORDER)
        self.actions.joint_pos.preserve_order = True
        self.commands.motion.reference_joint_names = tuple(JOINT_ORDER)
        self.commands.motion.class_type = passive_mdp.PassiveMotionCommand
        self.rewards.tracking.func = passive_mdp.capture_reward
        self.terminations.fallen.func = passive_mdp.fallen
        # The light passive toe needs 1 ms integration; actions remain at 50 Hz.
        physics = _newton_physics()
        physics.solver_cfg.njmax = 1024
        self.sim.physics.newton_mjwarp = physics
        self.sim.physics.default = physics
        self.sim.dt, self.decimation = 0.001, 20
        self.sim.render_interval = self.decimation

    def play_mode(self):
        super().play_mode()
        self.dynamics_randomization = False
        self.push_enabled = False
        self.events.recorded_dynamics = None


@configclass
class A3UGmtSuperMimicFallRecoveryEnvCfg(A3UGmtSuperMimicEnvCfg):
    """Passive-foot tracking with randomized fallen starts and get-up objectives."""

    sonic_rewards: bool = False
    fall_recovery: bool = True
    recovery_probability: float = 0.15
    recovery_grace_s: float = 3.0
    recovery_force: bool = False
    recovery_height_fraction: float = 0.6
    recovery_upright_min: float = 0.7
    recovery_align_height: float = 0.2
    recovery_align_gravity: float = 0.35
    recovery_height_std: float = 0.6
    recovery_ground_clearance: float = 0.01

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.class_type = recovery_mdp.FlatRecoveryMotionCommand
        self.rewards.tracking.func = recovery_mdp.capture_reward
        self.terminations.fallen.func = recovery_mdp.fallen

    def play_mode(self):
        super().play_mode()
        self.recovery_probability = 0.0


@configclass
class A3UGmtSuperMimicTerrainEnvCfg(A3USuperMimicTerrainEnvCfg):
    gmt_variant: bool = True
    dynamics_randomization: bool = True
    gmt_dynamics: dict = deepcopy(DEFAULT_DYNAMICS_RANGES)
    push_enabled: bool = True
    push_interval_s: tuple[float, float] = (3.0, 5.0)
    push_velocity: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)

    def __post_init__(self):
        super().__post_init__()
        configure_gmt_variant(self)
        self.scene.terrain.class_type = "whole_body_tracking.tasks.supermimic.gmt_terrain:GmtSuperMimicTerrainImporter"

    def play_mode(self):
        super().play_mode()
        self.dynamics_randomization = False
        self.push_enabled = False
        self.events.recorded_dynamics = None
