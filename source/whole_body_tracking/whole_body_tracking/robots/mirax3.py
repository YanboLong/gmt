import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from whole_body_tracking.robots.actuator import DelayedImplicitActuatorCfg, SmoothIdealPDActuatorCfg
from whole_body_tracking.assets import ASSET_DIR

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

MIRAX3_CYLINDER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/mirax_description/mirax3/mirax3.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.78),
        joint_pos={
            ".*_hip_pitch_joint": -0.24,
            "left_hip_yaw_joint": -0.12,
            "right_hip_yaw_joint": 0.12,
            ".*_knee_joint": 0.48,
            ".*_ankle_pitch_joint": -0.24,
            ".*_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.05,
            "right_shoulder_roll_joint": -0.05,
            ".*_elbow_pitch_joint": -0.8,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": SmoothIdealPDActuatorCfg(
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_pitch_joint": 130.0,
                ".*_hip_roll_joint": 70.0,
                ".*_hip_yaw_joint": 60.0,
                ".*_knee_joint": 130.0,
            },
            velocity_limit_sim={
                ".*_hip_pitch_joint": 15.0,
                ".*_hip_roll_joint": 15.0,
                ".*_hip_yaw_joint": 15.0,
                ".*_knee_joint": 15.0,
            },
            stiffness={
                ".*_hip_pitch_joint": 120,
                ".*_hip_roll_joint": 120,
                ".*_hip_yaw_joint": 80,
                ".*_knee_joint": 140,
            },
            damping={
                ".*_hip_pitch_joint": 6,
                ".*_hip_roll_joint": 6,
                ".*_hip_yaw_joint": 4,
                ".*_knee_joint": 7,
            },
            armature={
                ".*_hip_pitch_joint": 0.03,
                ".*_hip_roll_joint": 0.03,
                ".*_hip_yaw_joint": 0.03,
                ".*_knee_joint": 0.03,
            },
            min_delay_sec=0.005,
            max_delay_sec=0.03,
            control_period=0.005,
        ),
        "feet": SmoothIdealPDActuatorCfg(
            effort_limit_sim=50.0,
            velocity_limit_sim=8.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=40,
            damping=2,
            armature=0.05,
            min_delay_sec=0.005,
            max_delay_sec=0.03,
            control_period=0.005,
        ),
        "waist_yaw": SmoothIdealPDActuatorCfg(
            effort_limit_sim=60,
            velocity_limit_sim=3.0,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=100,
            damping=10,
            armature=0.05,
            min_delay_sec=0.2,
            max_delay_sec=0.4,
            control_period=0.005,
        ),
        # "arms1": DelayedImplicitActuatorCfg(
        #     joint_names_expr=[
        #         ".*_shoulder_pitch_joint",
        #         ".*_shoulder_roll_joint",
        #         ".*_shoulder_yaw_joint",
        #     ],
        #     effort_limit_sim={
        #         ".*_shoulder_pitch_joint": 25.0,
        #         ".*_shoulder_roll_joint": 25.0,
        #         ".*_shoulder_yaw_joint": 25.0,
        #     },
        #     velocity_limit_sim={
        #         ".*_shoulder_pitch_joint": 3.0,
        #         ".*_shoulder_roll_joint": 3.0,
        #         ".*_shoulder_yaw_joint": 3.0,
        #     },
        #     stiffness={
        #         ".*_shoulder_pitch_joint": 20,
        #         ".*_shoulder_roll_joint": 20,
        #         ".*_shoulder_yaw_joint": 20,
        #     },
        #     damping={
        #         ".*_shoulder_pitch_joint": 2,
        #         ".*_shoulder_roll_joint": 2,
        #         ".*_shoulder_yaw_joint": 2,
        #     },
        #     armature={
        #         ".*_shoulder_pitch_joint": 0.03,
        #         ".*_shoulder_roll_joint": 0.03,
        #         ".*_shoulder_yaw_joint": 0.03,
        #     },
        #     min_delay = 40,
        #     max_delay = 80,
        # ),
        # "arms2": DelayedImplicitActuatorCfg(
        #     joint_names_expr=[
        #         ".*_elbow_pitch_joint",
        #         ".*_elbow_yaw_joint",
        #         ".*_wrist_pitch_joint",
        #     ],
        #     effort_limit_sim={
        #         ".*_elbow_pitch_joint": 25.0,
        #         ".*_elbow_yaw_joint": 5.0,
        #         ".*_wrist_pitch_joint": 5.0,
        #     },
        #     velocity_limit_sim={
        #         ".*_elbow_pitch_joint": 3.0,
        #         ".*_elbow_yaw_joint": 3.0,
        #         ".*_wrist_pitch_joint": 3.0,
        #     },
        #     stiffness={
        #         ".*_elbow_pitch_joint": 20,
        #         ".*_elbow_yaw_joint": 10,
        #         ".*_wrist_pitch_joint": 10,
        #     },
        #     damping={
        #         ".*_elbow_pitch_joint": 2,
        #         ".*_elbow_yaw_joint": 1,
        #         ".*_wrist_pitch_joint": 1,
        #     },
        #     armature={
        #         ".*_elbow_pitch_joint": 0.03,
        #         ".*_elbow_yaw_joint": 0.03,    
        #         ".*_wrist_pitch_joint": 0.03,
        #     },
        #     min_delay = 12,
        #     max_delay = 28,
        # ),
        "arms1": SmoothIdealPDActuatorCfg(
            # min_delay_sec=0.2,
            # max_delay_sec=0.4,
            min_delay_sec=0.15,
            max_delay_sec=0.3,
            control_period=0.005,
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 3.0,
                ".*_shoulder_roll_joint": 3.0,
                ".*_shoulder_yaw_joint": 3.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 20,
                ".*_shoulder_roll_joint": 20,
                ".*_shoulder_yaw_joint": 20,
            },
            damping={
                ".*_shoulder_pitch_joint": 2,
                ".*_shoulder_roll_joint": 2,
                ".*_shoulder_yaw_joint": 2,
            },
            armature={
                ".*_shoulder_pitch_joint": 0.03,
                ".*_shoulder_roll_joint": 0.03,
                ".*_shoulder_yaw_joint": 0.03,
            },
        ),
        "arms2": SmoothIdealPDActuatorCfg(
            # min_delay_sec=0.08,
            # max_delay_sec=0.14,
            min_delay_sec=0.1,
            max_delay_sec=0.3,
            control_period=0.005,
            joint_names_expr=[
                ".*_elbow_pitch_joint",
                ".*_elbow_yaw_joint",
                ".*_wrist_pitch_joint",
            ],
            effort_limit_sim={
                ".*_elbow_pitch_joint": 25.0,
                ".*_elbow_yaw_joint": 5.0,
                ".*_wrist_pitch_joint": 5.0,
            },
            velocity_limit_sim={
                ".*_elbow_pitch_joint": 3.0,
                ".*_elbow_yaw_joint": 3.0,
                ".*_wrist_pitch_joint": 3.0,
            },
            stiffness={
                ".*_elbow_pitch_joint": 20,
                ".*_elbow_yaw_joint": 10,
                ".*_wrist_pitch_joint": 10,
            },
            damping={
                ".*_elbow_pitch_joint": 2,
                ".*_elbow_yaw_joint": 1,
                ".*_wrist_pitch_joint": 1,
            },
            armature={
                ".*_elbow_pitch_joint": 0.03,
                ".*_elbow_yaw_joint": 0.03,    
                ".*_wrist_pitch_joint": 0.03,
            },
        ),
    },
)

MIRAX3_ACTION_SCALE = {}
for a in MIRAX3_CYLINDER_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            MIRAX3_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
