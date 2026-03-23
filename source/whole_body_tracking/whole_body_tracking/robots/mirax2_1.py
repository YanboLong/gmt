import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from whole_body_tracking.robots.actuator import DelayedImplicitActuatorCfg, SmoothIdealPDActuatorCfg
from whole_body_tracking.assets import ASSET_DIR


MIRAX2_1_CYLINDER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/mirax_description/mirax2.1/urdf/mirax2.1.urdf",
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
        pos=(0.0, 0.0, 0.84),
        joint_pos={
            ".*_hip_pitch_joint": -0.4,
            ".*_knee_joint": 0.56,
            ".*_ankle_pitch_joint": -0.28,
            "left_hip_yaw_joint":  -0.2,
            "right_hip_yaw_joint": 0.2,
            
            "left_shoulder_pitch_joint" : 0.2, #0
            "left_shoulder_roll_joint" : 0.2, #0.16
            "left_shoulder_yaw_joint" : 0,
            "left_elbow_pitch_joint" : -0.8, # 0
            "left_elbow_yaw_joint" : 0,
            "left_wist_roll_joint" : 0,
            
            "right_shoulder_pitch_joint" : 0.2, #0
            "right_shoulder_roll_joint" : -0.2, #-0.16
            "right_shoulder_yaw_joint" : 0,
            "right_elbow_pitch_joint" : -0.8, # 0
            "right_elbow_yaw_joint" : 0.0,
            "right_wist_roll_joint" : 0,

            "head_yaw_joint" : 0,
            "head_pitch_joint" : 0,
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
                ".*_hip_pitch_joint": 140.0,
                ".*_hip_roll_joint": 140.0,
                ".*_hip_yaw_joint": 80.0,
                ".*_knee_joint": 140.0,
            },
            velocity_limit_sim={
                ".*_hip_pitch_joint": 12.0,
                ".*_hip_roll_joint": 12.0,
                ".*_hip_yaw_joint": 12.0,
                ".*_knee_joint": 12.0,
            },
            stiffness={
                ".*_hip_pitch_joint": 100,
                ".*_hip_roll_joint": 100,
                ".*_hip_yaw_joint": 40,
                ".*_knee_joint": 100,
            },
            damping={
                ".*_hip_pitch_joint": 6.3665,
                ".*_hip_roll_joint": 6.3665,
                ".*_hip_yaw_joint": 2.5466,
                ".*_knee_joint": 6.3665,
            },
            armature=0.03,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.01, 0.01),
        ),
        "feet": SmoothIdealPDActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=8.0,
            stiffness=28.5,
            damping=1.8144,
            armature=0.03,   
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.02, 0.02),
        ),
        "waist": SmoothIdealPDActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
                "waist_roll_joint",
                "torso_pitch_joint"
            ],
            effort_limit_sim={
                "waist_yaw_joint": 80.0,
                "waist_roll_joint": 40.0,
                "torso_pitch_joint": 40.0,
            },
            velocity_limit_sim={
                "waist_yaw_joint": 12.0,
                "waist_roll_joint": 12.0,
                "torso_pitch_joint": 12.0,
            },
            stiffness={
                "waist_yaw_joint": 40,
                "waist_roll_joint": 28.5,
                "torso_pitch_joint": 28.5,
            },
            damping={
                "waist_yaw_joint": 2.5466,
                "waist_roll_joint": 1.8144,
                "torso_pitch_joint": 1.8144,
            },
            armature=0.03,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.02, 0.02),
        ),
        "arms": SmoothIdealPDActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_yaw_joint",
                ".*_wist_roll_joint",
            ],
            effort_limit_sim=25.0,
            velocity_limit_sim=12,
            stiffness=14.25,
            damping=0.9072,
            armature=0.03,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.01, 0.01),
        ),
        "head": SmoothIdealPDActuatorCfg(
            joint_names_expr=[
                "head_yaw_joint",
                "head_pitch_joint",
            ],
            effort_limit_sim=25,
            velocity_limit_sim=12.0,
            stiffness=14.25,
            damping=0.9072,
            armature=0.03,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.01, 0.01),
        ),
    },
)

MIRAX2_1_ACTION_SCALE = {}
for a in MIRAX2_1_CYLINDER_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            MIRAX2_1_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
