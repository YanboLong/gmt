"""Separate GMT SuperMimic presets; existing SuperMimic task defaults are unchanged."""

from copy import deepcopy

from isaaclab.managers import EventTermCfg
from isaaclab.utils import configclass

from whole_body_tracking.supermimic.gmt_randomization import DEFAULT_DYNAMICS_RANGES, push_interval_steps
from whole_body_tracking.tasks.tracking.presets import TrackingPhysicsCfg

from . import gmt_mdp
from .env_cfg import A3USuperMimicEnvCfg
from .terrain_env_cfg import A3USuperMimicTerrainEnvCfg


def _newton_physics():
    physics = deepcopy(TrackingPhysicsCfg().newton_mjwarp)
    physics.solver_cfg.class_type = "whole_body_tracking.supermimic.gmt_physics:NewtonGmtMJWarpManager"
    physics.solver_cfg.njmax = 512
    # This copied NewtonCfg has already run __post_init__, which derives the
    # dispatch class from solver_cfg. Keep that derived value in sync.
    physics.class_type = physics.solver_cfg.class_type
    physics.solver_cfg.use_mujoco_contacts = True
    physics.collision_cfg = None
    # Environment decimation already calls the simulator four times at 5 ms.
    # An extra Newton subdivision here would change the reference integration.
    physics.num_substeps = 1
    return physics


@configclass
class GmtSuperMimicPhysicsCfg(TrackingPhysicsCfg):
    newton_mjwarp = _newton_physics()
    default = newton_mjwarp


def configure_gmt_variant(cfg):
    """Update only the independent config instance created for a new task ID."""
    cfg.sim.physics = GmtSuperMimicPhysicsCfg()
    cfg.sim.dt, cfg.decimation = 0.005, 4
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
    gmt_variant: bool = True
    dynamics_randomization: bool = True
    gmt_dynamics: dict = deepcopy(DEFAULT_DYNAMICS_RANGES)
    push_enabled: bool = True
    push_interval_s: tuple[float, float] = (3.0, 5.0)
    push_velocity: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)

    def __post_init__(self):
        super().__post_init__()
        configure_gmt_variant(self)

    def play_mode(self):
        super().play_mode()
        self.dynamics_randomization = False
        self.push_enabled = False
        self.events.recorded_dynamics = None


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
