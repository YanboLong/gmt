"""A3U task for SuperMimic (separate from the existing A3U SONIC/PPO task)."""

from pathlib import Path

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import JointPositionActionCfg, time_out
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from whole_body_tracking.robots.a3u import A3U_ACTION_SCALE, JOINT_ORDER
from whole_body_tracking.supermimic.task_config import SuperMimicMdpCfg
from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import BODY_NAMES, A3USceneCfg
from whole_body_tracking.tasks.tracking.presets import A3UPhysicsCfg, TrackingRendererCfg

from . import mdp


@configclass
class ActionsCfg:
    joint_pos = JointPositionActionCfg(
        asset_name="robot", joint_names=list(JOINT_ORDER), preserve_order=True,
        scale=A3U_ACTION_SCALE, use_default_offset=True
    )


@configclass
class CommandsCfg:
    motion = mdp.SuperMimicMotionCommandCfg(
        asset_name="robot",
        motion_file=str(Path(__file__).resolve().parents[5] / "example/a3/CGC_Sideways_Posture_00122.npz"),
        resampling_time_range=(1e9, 1e9),
        anchor_body_name="pelvis_link",
        body_names=BODY_NAMES,
        reference_joint_names=tuple(JOINT_ORDER),
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range={
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        },
        joint_position_range=(-0.1, 0.1),
        spawn_ground_clearance=0.0,
        motion_freq_jitter_prob=0.0,
        difficulty_power=0.0,
        motion_metrics_log_interval=0,
        sampling_stats_csv_interval=0,
        adaptive_bin_duration_s=1.0,
        debug_vis=False,
    )


@configclass
class ObservationsCfg:
    @configclass
    class StateCfg(ObservationGroupCfg):
        value = ObservationTermCfg(func=mdp.state_observation)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class ContextCfg(ObservationGroupCfg):
        value = ObservationTermCfg(func=mdp.sim_context)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    state: StateCfg = StateCfg()
    context: ContextCfg = ContextCfg()


@configclass
class RewardsCfg:
    tracking = RewardTermCfg(func=mdp.capture_reward, weight=1.0)


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=time_out, time_out=True)
    clip_end = TerminationTermCfg(func=mdp.clip_end, time_out=True)
    fallen = TerminationTermCfg(func=mdp.fallen)


@configclass
class EventsCfg:
    friction = EventTermCfg(
        func=mdp.RecordedFriction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    calibration_com = EventTermCfg(func=mdp.calibration_and_com, mode="startup")


@configclass
class A3USuperMimicEnvCfg(ManagerBasedRLEnvCfg):
    mdp: SuperMimicMdpCfg = SuperMimicMdpCfg()
    passive_foot: bool = True
    fall_recovery: bool = False
    sampler_numerical_safety: bool = True
    reward_body_velocity: str = "link_origin"
    sim: SimulationCfg = SimulationCfg(physics=A3UPhysicsCfg())
    renderer: TrackingRendererCfg = TrackingRendererCfg()
    scene: A3USceneCfg = A3USceneCfg(num_envs=4096, env_spacing=2.5)
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation, self.sim.dt = 20, 0.001
        self.sim.render_interval = self.decimation
        self.episode_length_s = 10.0
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(2.5, 2.5, 1.5))
        self.scene.contact_forces = None  # No collision reward head; physical self-collision remains enabled.

    def play_mode(self):
        super().play_mode()
        self.commands.motion.play_mode = True
        self.events.friction.params["static_friction_range"] = (1.0, 1.0)
        self.events.friction.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.calibration_com = None

    def evaluation_mode(self):
        """One complete, deterministic motion per slot; only falls and clip ends stop it."""
        self.play_mode()
        self.commands.motion.evaluation = True
        self.terminations.time_out = None
