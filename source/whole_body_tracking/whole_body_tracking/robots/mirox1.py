import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from whole_body_tracking.robots.actuator import DelayedImplicitActuatorCfg, SmoothIdealPDActuatorCfg
from whole_body_tracking.assets import ASSET_DIR

TORQUE_SCALE = 0.8

MIROX1_CYLINDER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/mirox1-1/urdf/mirox1-1.urdf",
        #asset_path=f"{ASSET_DIR}/mirax_description/mirax3/mirax3.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.PhysxRigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.PhysxArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.89),
        joint_pos={
            ".*_hip_pitch_joint": -0.12,
            ".*_knee_joint": 0.24,
            ".*_ankle_pitch_joint": -0.12,
            "left_shoulder_roll_joint": 0.15,
            "right_shoulder_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # Existing motion npz files were authored in Isaac Lab 2.x PhysX order.
    joint_ordering="physx",
    body_ordering="physx",
    actuators={
        "legs": SmoothIdealPDActuatorCfg(
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_knee_joint",
            ],
            joint_effort_limit={
                ".*_hip_pitch_joint": 200.0 * TORQUE_SCALE,
                ".*_hip_roll_joint": 200.0 * TORQUE_SCALE,
                ".*_hip_yaw_joint": 80.0 * TORQUE_SCALE,
                ".*_knee_joint": 300.0 * TORQUE_SCALE,
            },
            joint_velocity_limit={
                ".*_hip_pitch_joint": 15.0,
                ".*_hip_roll_joint": 15.0,
                ".*_hip_yaw_joint": 15.0,
                ".*_knee_joint": 15.0,
            },
            stiffness={
                ".*_hip_pitch_joint": 160,
                ".*_hip_roll_joint": 160,
                ".*_hip_yaw_joint": 100,
                ".*_knee_joint": 200,
            },
            damping={
                ".*_hip_pitch_joint": 10,
                ".*_hip_roll_joint": 10,
                ".*_hip_yaw_joint": 6,
                ".*_knee_joint": 12,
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
            joint_effort_limit=80.0 * TORQUE_SCALE,
            joint_velocity_limit=8.0,
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            stiffness=60,
            damping=3,
            armature=0.05,
            min_delay_sec=0.005,
            max_delay_sec=0.03,
            control_period=0.005,
        ),
        "waist_yaw": SmoothIdealPDActuatorCfg(
            joint_effort_limit=80 * TORQUE_SCALE,
            joint_velocity_limit=15,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=100,
            damping=10,
            armature=0.05,
            min_delay_sec=0.005,
            max_delay_sec=0.03,
            control_period=0.005,
        ),
        
        "arms": SmoothIdealPDActuatorCfg(
            min_delay_sec=0.005,
            max_delay_sec=0.03,
            control_period=0.005,
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_elbow_joint",
            ],
            joint_effort_limit={
                ".*_shoulder_pitch_joint": 60.0 * TORQUE_SCALE,
                ".*_shoulder_roll_joint": 30.0 * TORQUE_SCALE,
                ".*_elbow_joint": 30.0 * TORQUE_SCALE,
            },
            joint_velocity_limit={
                ".*_shoulder_pitch_joint": 15.0,
                ".*_shoulder_roll_joint": 15.0,
                ".*_elbow_joint": 15.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 40,
                ".*_shoulder_roll_joint": 20,
                ".*_elbow_joint": 20,
            },
            damping={
                ".*_shoulder_pitch_joint": 4,
                ".*_shoulder_roll_joint": 2,
                ".*_elbow_joint": 2,
            },
            armature={
                ".*_shoulder_pitch_joint": 0.03,
                ".*_shoulder_roll_joint": 0.03,
                ".*_elbow_joint": 0.03,
            },
        ),
    },
)

MIROX1_ACTION_SCALE = {}
for a in MIROX1_CYLINDER_CFG.actuators.values():
    e = a.joint_effort_limit
    s = a.stiffness
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            MIROX1_ACTION_SCALE[n] = 0.25 * e[n] / s[n]
