from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg

import whole_body_tracking.tasks.tracking.mdp as mdp
from whole_body_tracking.tasks.tracking.presets import TrackingPhysicsCfg, TrackingRendererCfg

##
# Scene definition
##

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    # robots
    robot: ArticulationCfg = MISSING
    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=True
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0, 0.03),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        proprioception_obs = ObsTerm(
            func=mdp.proprioception_observations, 
            params={"command_name": "motion","history_length": 10}
        )

        command_obs = ObsTerm(
            func=mdp.motion_command_observations,
            params={"command_name": "motion", "num_past": 0, "num_future": 9}
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command_obs = ObsTerm(
            func=mdp.motion_command_observations,
            params={"command_name": "motion", "num_past": 0, "num_future": 1}
        )
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, scale=2, history_length=2)
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, history_length=2)
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        joint_default_pos = ObsTerm(func=mdp.robot_joint_default_pos, params={"command_name": "motion"})
        actions = ObsTerm(func=mdp.last_action)

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.6, 1.4),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 256,
        },
    )

    add_base_mass=EventTerm(
        func=mdp.randomize_rigid_body_mass, 
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link", "torso_pitch_link"]),
            "mass_distribution_params": (-2.0, 5.0),
            "operation": "add",
        },
    )

    rand_link_mass=EventTerm(
        func=mdp.randomize_rigid_body_mass, 
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
        },
    )

    rand_joint_parameter=EventTerm(
        func=mdp.randomize_joint_parameters, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "armature_distribution_params": (0.01, 0.1),
            "friction_distribution_params": (0.01, 0.03),
            "operation" : "abs",
        },
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos_start,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", 
            joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    add_joint_default_pos_ankle = EventTerm(
        func=mdp.randomize_joint_default_pos_reset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", 
            joint_names=[
                ".*_ankle_pitch_joint", 
                ".*_ankle_roll_joint",
                "waist_roll_joint",
                "torso_pitch_joint"
            ]),
            "pos_distribution_params": (-0.03, 0.03),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_pitch_link"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )

    add_hand_mass=EventTerm(
        func=mdp.randomize_rigid_body_mass, 
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_elbow_yaw_link","right_elbow_yaw_link"]),
            "mass_distribution_params": (0, 2.0),
            "operation": "add",
        },
    )
    hand_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_elbow_yaw_link","right_elbow_yaw_link"]),
            "com_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (0, -0.1)},
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=1.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )

    # motion_base_ori = RewTerm(
    #     func=mdp.motion_base_orientation_error_exp,
    #     weight=0.5,
    #     params={"command_name": "motion", "std": 0.4},
    # )

    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )

    # motion_ee_body_pos = RewTerm(
    #     func=mdp.motion_relative_body_position_error_exp,
    #     weight=1.0,
    #     params={"command_name": "motion", "std": 0.1, 
    #             "body_names": ["left_ankle_roll_link", "right_ankle_roll_link", 
    #             "left_elbow_yaw_link", "right_elbow_yaw_link"]},
    # )

    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )

    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )

    motion_feet_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=0.3,
        params={"command_name": "motion", "std": 0.5, 
            "body_names": ["left_ankle_roll_link", "right_ankle_roll_link"],
            "penalty_factor": 0.3},
    )
    
    motion_feet_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=0.3,
        params={"command_name": "motion", "std": 1.57, 
            "body_names": ["left_ankle_roll_link", "right_ankle_roll_link"],
            "penalty_factor": 0.3},
    )

    motion_joint_pos = RewTerm(
        func=mdp.motion_joint_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.6},
    )

    anchor_height_error_penalty = RewTerm(
        func=mdp.anchor_height_error_penalty,
        weight=-10.0,
        params={"command_name": "motion"},
    )

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-2e-1)

    applied_torque_limits = RewTerm(func=mdp.applied_torque_limits, weight=-1e-1)

    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-4e-5)

    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)

    knee_negative_power_penalty = RewTerm(
        func=mdp.knee_negative_power_penalty,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"]), 
        "deadband": 120.0, "power_norm": 400.0},
    )

    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )

    alive_reward = RewTerm(func=mdp.is_alive, weight=1.0) 
    
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_elbow_yaw_link$)(?!right_elbow_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )

    contact_forces = RewTerm(
        func=mdp.contact_forces,
        weight=-0.005,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
            ),
            "threshold": 300,
        },
    )

    foot_sliding_penalty = RewTerm(
        func=mdp.foot_sliding_penalty,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
            ),
            "contact_threshold": 5.0,
            "command_name": "motion",
            "motion_ref_link_lin_vel_xy_threshold": 0.25,
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.35,
                "curriculum_initial_threshold": 0.5,
                "curriculum_final_threshold": 0.2,
                "curriculum_warmup_s": 200,
                "curriculum_s": 3600,
                "curriculum_schedule": "linear"},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), 
                "command_name": "motion", "threshold": 0.8,
                "curriculum_initial_threshold": 0.95,
                "curriculum_final_threshold": 0.4,
                "curriculum_warmup_s": 200,
                "curriculum_s": 3600,
                "curriculum_schedule": "linear"},
    )
    foot_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "left_ankle_roll_link",
                "right_ankle_roll_link"
            ],
            "curriculum_initial_threshold": 0.4,
            "curriculum_final_threshold": 0.15,
            "curriculum_warmup_s": 200,
            "curriculum_s": 7200,
            "curriculum_schedule": "linear"
        },
    )
    # hand_body_pos = DoneTerm(
    #     func=mdp.bad_motion_body_pos_z_only,
    #     params={
    #         "command_name": "motion",
    #         "threshold": 0.4,
    #         "body_names": [
    #             "left_wrist_pitch_link",
    #             "right_wrist_pitch_link"
    #         ],
    #     },
    # )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    pass


##
# Environment configuration
##


@configclass
class TrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # SmoothIdealPD / delayed actuators run on the Lab path, not Newton-native actuators.
    sim: SimulationCfg = SimulationCfg(physics=TrackingPhysicsCfg(), use_newton_actuators=False)
    renderer: TrackingRendererCfg = TrackingRendererCfg()
    # Scene settings
    # scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    scene: MySceneCfg = MySceneCfg(num_envs=12288, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 10.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.5, 1.5, 1.5))

    def play_mode(self):
        """Disable training-time interval pushes for interactive play."""
        super().play_mode()
        self.events.push_robot = None
