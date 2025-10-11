# import isaaclab.sim as sim_utils
# from isaaclab.actuators import ImplicitActuatorCfg
# from isaaclab.assets.articulation import ArticulationCfg

# from whole_body_tracking.assets import ASSET_DIR

# ARMATURE_5020 = 0.003609725
# ARMATURE_7520_14 = 0.010177520
# ARMATURE_7520_22 = 0.025101925
# ARMATURE_4010 = 0.00425


ARMATURE_A10020_P1_12 = 0.077
ARMATURE_A8112_P1_18 = 0.052
ARMATURE_A6408_P2_25 = 0.046
ARMATURE_A8116_P1_18 = 0.064
ARMATURE_A4315_P2_36 = 0.036
ARMATURE_PH_17 = 0.2326
ARMATURE_PH_14 = 0.149
ARMATURE_PH_11 = 0.102
ARMATURE_PH_08 = 0.021

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_A10020_P1_12 = ARMATURE_A10020_P1_12 * NATURAL_FREQ**2
STIFFNESS_A8112_P1_18 = ARMATURE_A8112_P1_18 * NATURAL_FREQ**2
STIFFNESS_A6408_P2_25 = ARMATURE_A6408_P2_25 * NATURAL_FREQ**2
STIFFNESS_A8116_P1_18 = ARMATURE_A8116_P1_18 * NATURAL_FREQ**2
STIFFNESS_A4315_P2_36 = ARMATURE_A4315_P2_36 * NATURAL_FREQ**2
STIFFNESS_PH_17 = ARMATURE_PH_17 * NATURAL_FREQ**2
STIFFNESS_PH_14 = ARMATURE_PH_14 * NATURAL_FREQ**2
STIFFNESS_PH_11 = ARMATURE_PH_11 * NATURAL_FREQ**2
STIFFNESS_PH_08 = ARMATURE_PH_08 * NATURAL_FREQ**2

DAMPING_A10020_P1_12 = 2.0 * DAMPING_RATIO * ARMATURE_A10020_P1_12 * NATURAL_FREQ
DAMPING_A8112_P1_18 = 2.0 * DAMPING_RATIO * ARMATURE_A8112_P1_18 * NATURAL_FREQ
DAMPING_A6408_P2_25 = 2.0 * DAMPING_RATIO * ARMATURE_A6408_P2_25 * NATURAL_FREQ
DAMPING_A8116_P1_18 = 2.0 * DAMPING_RATIO * ARMATURE_A8116_P1_18 * NATURAL_FREQ
DAMPING_A4315_P2_36 = 2.0 * DAMPING_RATIO * ARMATURE_A4315_P2_36 * NATURAL_FREQ
DAMPING_PH_17 = 2.0 * DAMPING_RATIO * ARMATURE_PH_17 * NATURAL_FREQ
DAMPING_PH_14 = 2.0 * DAMPING_RATIO * ARMATURE_PH_14 * NATURAL_FREQ
DAMPING_PH_11 = 2.0 * DAMPING_RATIO * ARMATURE_PH_11 * NATURAL_FREQ
DAMPING_PH_08 = 2.0 * DAMPING_RATIO * ARMATURE_PH_08 * NATURAL_FREQ

MIRAX3_CYLINDER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/mirax3/urdf/mirax3/main.urdf",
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
        pos=(0.0, 0.0, 0.76),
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
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_pitch_joint": 150.0,
                ".*_hip_roll_joint": 90.0,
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
                ".*_hip_pitch_joint": STIFFNESS_A10020_P1_12,
                ".*_hip_roll_joint": STIFFNESS_A8112_P1_18,
                ".*_hip_yaw_joint": STIFFNESS_A6408_P2_25,
                ".*_knee_joint": STIFFNESS_A8116_P1_18,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_A10020_P1_12,
                ".*_hip_roll_joint": DAMPING_A8112_P1_18,
                ".*_hip_yaw_joint": DAMPING_A6408_P2_25,
                ".*_knee_joint": DAMPING_A8116_P1_18,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_A10020_P1_12,
                ".*_hip_roll_joint": ARMATURE_A8112_P1_18,
                ".*_hip_yaw_joint": ARMATURE_A6408_P2_25,
                ".*_knee_joint": ARMATURE_A8116_P1_18,
            },
        ),
        "feet": ImplicitActuatorCfg(
            effort_limit_sim=30.0,
            velocity_limit_sim=8.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=2.0 * STIFFNESS_A4315_P2_36,
            damping=2.0 * DAMPING_A4315_P2_36,
            armature=2.0 * ARMATURE_A4315_P2_36,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            effort_limit_sim=60,
            velocity_limit_sim=3.0,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=STIFFNESS_PH_17,
            damping=DAMPING_PH_17,
            armature=ARMARTURE_PH_17,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_yaw_joint",
                ".*_wrist_pitch_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 25.0,
                ".*_shoulder_roll_joint": 25.0,
                ".*_shoulder_yaw_joint": 25.0,
                ".*_elbow_pitch_joint": 25.0,
                ".*_elbow_yaw_joint": 25.0,
                ".*_wrist_pitch_joint": 25.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 3.0,
                ".*_shoulder_roll_joint": 3.0,
                ".*_shoulder_yaw_joint": 3.0,
                ".*_elbow_pitch_joint": 3.0,
                ".*_elbow_yaw_joint": 3.0,
                ".*_wrist_pitch_joint": 3.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": STIFFNESS_PH_14,
                ".*_shoulder_roll_joint": STIFFNESS_PH_14,
                ".*_shoulder_yaw_joint": STIFFNESS_PH_14,
                ".*_elbow_pitch_joint": STIFFNESS_PH_11,
                ".*_elbow_yaw_joint": STIFFNESS_PH_11,
                ".*_wrist_pitch_joint": STIFFNESS_PH_08,
            },
            damping={
                ".*_shoulder_pitch_joint": DAMPING_PH_14,
                ".*_shoulder_roll_joint": DAMPING_PH_14,
                ".*_shoulder_yaw_joint": DAMPING_PH_14,
                ".*_elbow_pitch_joint": DAMPING_PH_11,
                ".*_elbow_yaw_joint": DAMPING_PH_11,
                ".*_wrist_pitch_joint": DAMPING_PH_08,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_PH_14,
                ".*_shoulder_roll_joint": ARMATURE_PH_14,
                ".*_shoulder_yaw_joint": ARMATURE_PH_14,
                ".*_elbow_pitch_joint": ARMATURE_PH_11,
                ".*_elbow_yaw_joint": ARMATURE_PH_11,    
                ".*_wrist_pitch_joint": ARMATURE_PH_08,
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
