from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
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


MIRAX2_1_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.5,
            noise_range=(-0.01, 0.02),
            noise_step=0.005,
            border_width=0.25,
        ),
    },
)


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane", # "generator",
        # terrain_generator=MIRAX2_1_TERRAINS_CFG,
        # max_init_terrain_level=5,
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
        debug_vis=False,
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
        prim_path="{ENV_REGEX_NS}/Robot/.*", 
        history_length=3, 
        track_air_time=True, 
        force_threshold=10.0, 
        debug_vis=False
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
        # 难度采样：权重 = 时长 × (难度 / 中位数)^2，难度 = 误差 + 0.1 × 失败率，倍数夹在 [0.25, 4]。
        # 按上一轮 step_00020000.csv 估算，每秒采样倍数约为 boxing 2.0、jump 2.0、ground 2.6、
        # walk 0.57、househole 0.28；要更激进可把 power 改 3。
        difficulty_power=2.0,
        difficulty_fail_weight=0.1,
        difficulty_min_mult=0.25,
        difficulty_max_mult=4.0,
        sampling_uniform_floor=0.02,
        # 采样误差加上 anchor 高度误差：相对系身体误差看不见「没跳起来」。
        # 单步误差封在 1 m，避免炸飞的几十米峰值抬高中位数。
        tracking_anchor_z_weight=1.0,
        tracking_error_clip=1.0,
        # bin 级：降低均匀底数和核的拖尾，让起始帧更集中在最差的那段前面。
        adaptive_uniform_ratio=0.02,
        adaptive_lambda=0.4,
        # bin 2 s：能定位到起跳前 2 s 内，而不是 5 s。bin 变短后每个 bin 每次经过只累计
        # 100 步，可靠度阈值按比例从 1000 降到 400（都约等于经过 4 次）。
        adaptive_bin_duration_s=2.0,
        tracking_bin_min_steps=400.0,
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)
    # joint_pos = mdp.MotionOffsetJointPositionActionCfg(asset_name="robot", joint_names=[".*"], command_name="motion")

@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        proprioception_obs = ObsTerm(
            func=mdp.proprioception_observations, 
            params={"history_length": 10, "apply_noise": True, "history_key": "actor_obs_noise"},
            clip=(-50, 50)
        )

        command_obs = ObsTerm(
            func=mdp.motion_command_observations,
            params={"command_name": "motion", "num_past": 0, "num_future": 9, "step": 1, "apply_noise": True},
            clip=(-50, 50)
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):

        command_obs = ObsTerm(
            func=mdp.motion_command_observations_critic,
            params={"command_name": "motion", "num_past": 0, "num_future": 9, "step": 1},
            clip=(-50, 50)
        )
        proprioception_obs = ObsTerm(
            func=mdp.proprioception_observations, 
            params={"history_length": 10, "apply_noise": False, "history_key": "critic_obs"},
            clip=(-50, 50)
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, history_length=10, clip=(-50, 50))
        
        robot_body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"}, clip=(-50, 50))
        motion_body_pos = ObsTerm(func=mdp.motion_body_pos_b, params={"command_name": "motion"}, clip=(-50, 50))

        # body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"}, clip=(-50, 50))
        
        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CleanCommandCfg(ObsGroup):
        """与 policy 命令窗布局一致、但不加噪声；供 SONIC L_recon / L_cycle 作监督目标。"""

        command_obs = ObsTerm(
            func=mdp.motion_command_observations,
            params={"command_name": "motion", "num_past": 0, "num_future": 9, "step": 1, "apply_noise": False},
            clip=(-50, 50),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()
    clean_command: CleanCommandCfg = CleanCommandCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )

    add_base_mass=EventTerm(
        func=mdp.randomize_rigid_body_mass, 
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso_pitch_link"]),
            "mass_distribution_params": (-2.0, 5.0),
            "operation": "add",
        },
    )

    rand_link_mass=EventTerm(
        func=mdp.randomize_rigid_body_mass, 
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )

    rand_joint_friction_arms_head = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_shoulder_pitch_joint",
                    ".*_shoulder_roll_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_elbow_pitch_joint",
                    ".*_elbow_yaw_joint",
                    ".*_wist_roll_joint",
                    "head_yaw_joint",
                    "head_pitch_joint",
                ],
            ),
            "armature_distribution_params": (0.005, 0.1),
            "friction_distribution_params": (0.001, 0.01),
            "operation": "abs",
        },
    )
    rand_joint_friction_non_arm = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_pitch_joint",
                    ".*_hip_roll_joint",
                    ".*_hip_yaw_joint",
                    ".*_knee_joint",
                    ".*_ankle_pitch_joint",
                    ".*_ankle_roll_joint",
                    "waist_yaw_joint",
                    "waist_roll_joint",
                    "torso_pitch_joint",
                ],
            ),
            "armature_distribution_params": (0.01, 0.12),
            "friction_distribution_params": (0.005, 0.03),
            "operation": "abs",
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

    # add_joint_default_pos_ankle = EventTerm(
    #     func=mdp.randomize_joint_default_pos_reset,
    #     mode="reset",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", 
    #         joint_names=[
    #             ".*_ankle_pitch_joint", 
    #             ".*_ankle_roll_joint",
    #             "waist_roll_joint",
    #             "torso_pitch_joint"
    #         ]),
    #         "pos_distribution_params": (-0.03, 0.03),
    #         "operation": "add",
    #     },
    # )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_pitch_link"),
            "com_range": {"x": (-0.05, 0.08), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 5.0),
        params={
            "velocity_range": VELOCITY_RANGE,
        },
    )

    add_hand_mass=EventTerm(
        func=mdp.randomize_rigid_body_mass, 
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_wist_roll_link","right_wist_roll_link"]),
            "mass_distribution_params": (-1.0, 2.0),
            "operation": "add",
        },
    )
    hand_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_wist_roll_link","right_wist_roll_link"]),
            "com_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (0.15, -0.15)},
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )

    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )

    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )


    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0, "penalty_factor": 0.0},
    )
    
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14, "penalty_factor": 0.0},
    )

    tracking_vr_5point_local = RewTerm(
        func=mdp.tracking_local_vr_5point_error,
        weight=2.0,
        params={
            "command_name": "motion",
            "std": 0.1,
            "body_names": [
                "head_pitch_link",
                "left_wist_roll_link",
                "right_wist_roll_link",
                "left_ankle_roll_link",
                "right_ankle_roll_link",
            ],
            "body_offsets": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, -0.18],
                [0.0, 0.0, -0.18],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
        },
    )

    anti_shake_ang_vel = RewTerm(
        func=mdp.anti_shake_ang_vel_l2,
        weight=-5e-3,
        params={
            "command_name": "motion",
            "threshold": 1.5,
            "body_names": ["left_wist_roll_link", "right_wist_roll_link", "head_pitch_link"],
        },
    )

    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-1)

    # joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-4e-5)

    energy_consumption = RewTerm(
        func=mdp.energy_consumption,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    # 放过双脚、双腕、双肘，其余连杆接触力超过阈值即计一次。
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)"
                    r"(?!left_wist_roll_link$)(?!right_wist_roll_link$)"
                    r"(?!left_elbow_pitch_link$)(?!right_elbow_pitch_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )

    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )

    # foot_sliding_penalty = RewTerm(
    #     func=mdp.foot_sliding_penalty,
    #     weight=-2.0,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
    #         "sensor_cfg": SceneEntityCfg(
    #             "contact_forces",
    #             body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
    #         ),
    #         "contact_threshold": 5.0,
    #         "command_name": "motion",
    #         "motion_ref_link_lin_vel_xy_threshold": 0.25,
    #     },
    # )

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), 
                "command_name": "motion", "threshold": 0.8},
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

    push_velocity = CurrTerm(
        func=mdp.push_velocity_curriculum,
        params={
            "term_name": "push_robot",
            "initial_velocity_mult": 0.2,
            "final_velocity_mult": 1.0,
            "warmup_steps": 120000, # 5000 policy iterations
            "ramp_steps": 480000,   # 20000 policy iterations
            "schedule": "linear",
            "update_every": 1000,
        },
    )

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
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = False
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.5, 1.5, 1.5))

    def play_mode(self):
        """Disable training-time interval pushes for interactive play."""
        super().play_mode()
        self.events.push_robot = None
        if hasattr(self.curriculum, "push_velocity"):
            self.curriculum.push_velocity = None
