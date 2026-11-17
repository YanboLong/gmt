"""A3U Sonic tracking env. Independent A3U simulation and training configuration."""
from __future__ import annotations

import isaaclab.sim as sim_utils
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
from isaaclab.visualizers import VisualizerCfg

import whole_body_tracking.tasks.tracking.mdp as mdp
from whole_body_tracking.robots.a3u import A3U_ACTION_SCALE, JOINT_ORDER
from whole_body_tracking.robots.a3u_names import TRACKED_BODY_NAMES as BODY_NAMES
from whole_body_tracking.robots.a3u_passive import A3U_PASSIVE_CFG, PASSIVE_BODY_NAMES
from whole_body_tracking.tasks.tracking.presets import A3UPhysicsCfg, TrackingRendererCfg

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}

KNEE_LINKS = ["left_knee_Link", "right_knee_Link"]
# 跟踪与负载随机化使用两个腕部刚体；hand 几何节点不在训练刚体/NPZ 参考列表中。
HANDS = ["left_wrist_yaw_Link", "right_wrist_yaw_Link"]
CONTACT_HANDS = HANDS + ["left_hand_Link", "right_hand_Link"]
FEET = ["left_ankle_roll_Link", "right_ankle_roll_Link"]
ELBOWS = ["left_elbow_Link", "right_elbow_Link"]
SHOULDERS = ["left_shoulder_yaw_Link", "right_shoulder_yaw_Link"]
_CONTACT_ALLOWED = CONTACT_HANDS + FEET + ELBOWS + KNEE_LINKS + SHOULDERS + PASSIVE_BODY_NAMES
UNDESIRED_CONTACT_EXPR = "^" + "".join(f"(?!{name}$)" for name in _CONTACT_ALLOWED) + ".+$"


@configclass
class A3USceneCfg(InteractiveSceneCfg):
    """Terrain scene for the A3U tracker."""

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
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.25)),
        debug_vis=False,
    )
    robot: ArticulationCfg = A3U_PASSIVE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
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
        debug_vis=False,
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        anchor_body_name="pelvis_link",
        body_names=BODY_NAMES,
        reference_joint_names=tuple(JOINT_ORDER),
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
        difficulty_power=2.0,
        difficulty_fail_weight=0.1,
        difficulty_min_mult=0.25,
        difficulty_max_mult=4.0,
        sampling_uniform_floor=0.02,
        # 采样误差加上 anchor 高度误差：相对系身体误差看不见「没跳起来」。
        tracking_anchor_z_weight=1.0,
        tracking_error_clip=1.0,
        # bin 2 s：能定位到起跳前 2 s 内。可靠度阈值按比例从 1000 降到 400。
        adaptive_uniform_ratio=0.02,
        adaptive_lambda=0.4,
        adaptive_bin_duration_s=2.0,
        tracking_bin_min_steps=400.0,
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(JOINT_ORDER),
        preserve_order=True,
        scale=A3U_ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        proprioception_obs = ObsTerm(
            func=mdp.proprioception_observations,
            params={"history_length": 10, "apply_noise": True, "history_key": "actor_obs_noise",
                    "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)},
            clip=(-50, 50),
        )
        command_obs = ObsTerm(
            func=mdp.motion_command_observations,
            params={"command_name": "motion", "num_past": 0, "num_future": 9, "step": 1, "apply_noise": True},
            clip=(-50, 50),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command_obs = ObsTerm(
            func=mdp.motion_command_observations_critic,
            params={"command_name": "motion", "num_past": 0, "num_future": 9, "step": 1},
            clip=(-50, 50),
        )
        proprioception_obs = ObsTerm(
            func=mdp.proprioception_observations,
            params={"history_length": 10, "apply_noise": False, "history_key": "critic_obs",
                    "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)},
            clip=(-50, 50),
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, history_length=10, clip=(-50, 50))
        robot_body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"}, clip=(-50, 50))
        motion_body_pos = ObsTerm(func=mdp.motion_body_pos_b, params={"command_name": "motion"}, clip=(-50, 50))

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

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()
    clean_command: CleanCommandCfg = CleanCommandCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # MuJoCo 摩擦取两接触体的最大值、只有一个系数、没有恢复系数：每个环境一个机器人摩擦，
    # 地面设为下限 0.3，采样值即实际生效值（PhysX 相乘时为 0.3～1.6 × 地面 1.0）。
    physics_material = EventTerm(
        func=mdp.randomize_robot_ground_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    physics_mass_other_links = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names="^(?!torso_Link$)(?!left_wrist_yaw_Link$)(?!right_wrist_yaw_Link$).+",
            ),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    physics_mass_torso = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_Link"),
            "mass_distribution_params": (0.8, 1.3),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    hand_payload_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=HANDS),
            "mass_distribution_params": (-0.2, 2.0),
            "operation": "add",
            "recompute_inertia": True,
            "min_mass": 0.05,
        },
    )
    # 官方 sonic_a3：按名义惯量和关节摩擦做比例缩放。第一次 reset 必采样，之后至少隔 24000 步。
    robot_joint_friction_armature_regular = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        min_step_count_between_reset=24000,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_hip_roll_joint",
                    ".*_hip_yaw_joint",
                    ".*_hip_pitch_joint",
                    ".*_knee_joint",
                    "waist_yaw_joint",
                    ".*_shoulder_pitch_joint",
                    ".*_shoulder_roll_joint",
                    ".*_shoulder_yaw_joint",
                    ".*_elbow_joint",
                    ".*_wrist_roll_joint",
                    ".*_wrist_pitch_joint",
                    ".*_wrist_yaw_joint",
                ],
            ),
            "armature_distribution_params": (0.9, 1.1),
            "friction_distribution_params": (1.0, 3.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    robot_joint_friction_armature_ankle_waist = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        min_step_count_between_reset=24000,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_ankle_pitch_joint",
                    ".*_ankle_roll_joint",
                    "waist_pitch_joint",
                    "waist_roll_joint",
                ],
            ),
            "armature_distribution_params": (0.8, 1.2),
            "friction_distribution_params": (1.0, 3.0),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos_start,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_Link"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 5.0),
        params={"velocity_range": VELOCITY_RANGE},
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
    # 独立跟踪 torso 的参考角速度，避免误差被全身平均摊薄，并允许参考中的主动转体。
    # 初始权重 0.25、容差 1 rad/s；可单独调整以验证躯干稳定性与动作跟踪的取舍。
    motion_torso_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=0.25,
        params={
            "command_name": "motion",
            "std": 1.0,
            "body_names": ["torso_Link"],
            "penalty_factor": 0.0,
        },
    )
    # 使用 sonic_for_a3/035 的 torso 局部虚拟头部偏移，与双手、双脚在 pelvis 局部系跟踪。
    # 五点平方误差统一平均后取指数；权重 2.5 保持原手脚 2.0 + 头部 0.5 的奖励上限，
    # 但头部误差现在会影响整个五点奖励，不再与手脚独立计算。
    tracking_vr_5point_local = RewTerm(
        func=mdp.tracking_local_vr_5point_error,
        weight=2.5,
        params={
            "command_name": "motion",
            "std": 0.1,
            "body_names": HANDS + FEET + ["torso_Link"],
            "body_offsets": [
                *[[0.0, 0.0, 0.0] for _ in range(4)],
                [0.0507937, 0.00056856, 0.55502408],
            ],
        },
    )
    anti_shake_ang_vel = RewTerm(
        func=mdp.anti_shake_ang_vel_l2,
        weight=-5e-3,
        params={"command_name": "motion", "threshold": 1.5, "body_names": HANDS},
    )
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-6,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-1)
    energy_consumption = RewTerm(
        func=mdp.energy_consumption,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[UNDESIRED_CONTACT_EXPR]),
            "threshold": 1.0,
        },
    )
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )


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
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    foot_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25, "body_names": FEET},
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    push_velocity = CurrTerm(
        func=mdp.push_velocity_curriculum,
        params={
            "term_name": "push_robot",
            "initial_velocity_mult": 0.2,
            "final_velocity_mult": 1.0,
            "warmup_steps": 120000,
            "ramp_steps": 480000,
            "schedule": "linear",
            "update_every": 1000,
        },
    )


@configclass
class A3UFlatEnvCfg(ManagerBasedRLEnvCfg):
    """A3U flat tracking environment."""

    passive_foot: bool = True
    sim: SimulationCfg = SimulationCfg(physics=A3UPhysicsCfg())
    renderer: TrackingRendererCfg = TrackingRendererCfg()
    scene: A3USceneCfg = A3USceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 20
        self.episode_length_s = 10.0
        self.sim.dt = 0.001
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = False
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.5, 1.5, 1.5))

    def play_mode(self):
        super().play_mode()
        from isaaclab_visualizers.kit import KitVisualizerCfg

        self.events.push_robot = None
        if hasattr(self.curriculum, "push_velocity"):
            self.curriculum.push_velocity = None
        self.sim.default_visualizer_cfg = KitVisualizerCfg(
            origin_type="asset",
            origin_track_path="robot",
            eye=(2.5, 2.5, 1.3),
            lookat=(0.0, 0.0, -0.2),
        )
        self.commands.motion.debug_vis = True
