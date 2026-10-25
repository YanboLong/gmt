"""A3U 29-DOF training articulation. Contract matches sonic_for_a3 A3_024_CYLINDER_CFG."""
import re

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from whole_body_tracking.assets import ASSET_DIR
from whole_body_tracking.robots.actuator import ScaledImplicitActuatorCfg

# Reflected rotor inertia, same formulas as gear_sonic.utils.a3_motor_params.
ARMATURE_PFP_78_58 = 30.118e-6 * 20.03 * 20.03
ARMATURE_PFP_93_65 = 138.5069e-6 * 21.906 * 21.906
ARMATURE_PFP_41_48 = 1.359e-6 * 24.415 * 24.415
ARMATURE_PFP_59_60 = 10.1374e-6 * 22.136 * 22.136
ARMATURE_PFP_110_75 = 300.851e-6 * 20.0 * 20.0

# Shared by Newton and PhysX. Native PhysX traversal differs.
JOINT_ORDER = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]
BODY_ORDER = [
    "pelvis_link",
    "left_hip_pitch_Link",
    "right_hip_pitch_Link",
    "waist_yaw_Link",
    "left_hip_roll_Link",
    "right_hip_roll_Link",
    "waist_roll_Link",
    "left_hip_yaw_Link",
    "right_hip_yaw_Link",
    "torso_Link",
    "left_knee_Link",
    "right_knee_Link",
    "left_shoulder_pitch_Link",
    "right_shoulder_pitch_Link",
    "left_ankle_pitch_Link",
    "right_ankle_pitch_Link",
    "left_shoulder_roll_Link",
    "right_shoulder_roll_Link",
    "left_ankle_roll_Link",
    "right_ankle_roll_Link",
    "left_shoulder_yaw_Link",
    "right_shoulder_yaw_Link",
    "left_elbow_Link",
    "right_elbow_Link",
    "left_wrist_roll_Link",
    "right_wrist_roll_Link",
    "left_wrist_pitch_Link",
    "right_wrist_pitch_Link",
    "left_wrist_yaw_Link",
    "right_wrist_yaw_Link",
]

A3U_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/a3_ultra_description_collision_opt/usd/a3u_29dof_mjcf/a3u_29dof.usda",
        variants={"Physics": "mujoco"},
        activate_contact_sensors=True,
        # Sim 6 importer parks convex collisions on instance prototypes.
        make_uninstanceable=True,
        rigid_props=sim_utils.PhysxRigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.09),
        joint_pos={
            "left_hip_pitch_joint": -0.1311,
            "right_hip_pitch_joint": -0.1311,
            "left_hip_roll_joint": 0.0056,
            "right_hip_roll_joint": -0.0056,
            "left_hip_yaw_joint": -0.0348,
            "right_hip_yaw_joint": 0.0348,
            "left_knee_joint": 0.2468,
            "right_knee_joint": 0.2468,
            "left_ankle_pitch_joint": -0.1204,
            "right_ankle_pitch_joint": -0.1204,
            "left_ankle_roll_joint": -0.0078,
            "right_ankle_roll_joint": 0.0078,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "left_shoulder_pitch_joint": 0.3,
            "right_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.12,
            "right_shoulder_roll_joint": -0.12,
            "left_shoulder_yaw_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.8,
            "right_elbow_joint": 0.8,
            "left_wrist_roll_joint": 0.0,
            "right_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    joint_ordering=JOINT_ORDER,
    body_ordering=BODY_ORDER,
    actuators={
        # Action scale is 0.25 * effort / stiffness, same as A3_024.
        "legs": ScaledImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_hip_pitch_joint",
                ".*_knee_joint",
            ],
            joint_effort_limit={
                ".*_hip_roll_joint": 220.0,
                ".*_hip_yaw_joint": 220.0,
                ".*_hip_pitch_joint": 220.0,
                ".*_knee_joint": 300.0,
            },
            joint_velocity_limit={
                ".*_hip_roll_joint": 12.042771838760874,
                ".*_hip_yaw_joint": 12.042771838760874,
                ".*_hip_pitch_joint": 12.042771838760874,
                ".*_knee_joint": 14.660765716752367,
            },
            stiffness={
                ".*_hip_roll_joint": 120.0,
                ".*_hip_yaw_joint": 80.0,
                ".*_hip_pitch_joint": 80.0,
                ".*_knee_joint": 250.0,
            },
            damping={
                ".*_hip_roll_joint": 4.0,
                ".*_hip_yaw_joint": 3.0,
                ".*_hip_pitch_joint": 3.0,
                ".*_knee_joint": 8.0,
            },
            armature={
                ".*_hip_roll_joint": ARMATURE_PFP_93_65,
                ".*_hip_yaw_joint": ARMATURE_PFP_93_65,
                ".*_hip_pitch_joint": ARMATURE_PFP_93_65,
                ".*_knee_joint": ARMATURE_PFP_110_75,
            },
            friction={
                ".*_hip_roll_joint": 0.15,
                ".*_hip_yaw_joint": 0.15,
                ".*_hip_pitch_joint": 0.15,
                ".*_knee_joint": 0.15,
            },
            dynamic_friction={
                ".*_hip_roll_joint": 0.1,
                ".*_hip_yaw_joint": 0.1,
                ".*_hip_pitch_joint": 0.1,
                ".*_knee_joint": 0.1,
            },
            action_scale_factor=0.25,
        ),
        "feet": ScaledImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            joint_effort_limit={
                ".*_ankle_pitch_joint": 118.2,
                ".*_ankle_roll_joint": 54.75,
            },
            joint_velocity_limit={
                ".*_ankle_pitch_joint": 10.8,
                ".*_ankle_roll_joint": 19.37,
            },
            stiffness={
                ".*_ankle_pitch_joint": 60.0,
                ".*_ankle_roll_joint": 60.0,
            },
            damping={
                ".*_ankle_pitch_joint": 1.2,
                ".*_ankle_roll_joint": 1.2,
            },
            armature={
                ".*_ankle_pitch_joint": ARMATURE_PFP_78_58 * 5.333,
                ".*_ankle_roll_joint": ARMATURE_PFP_78_58 * 1.66562,
            },
            friction={
                ".*_ankle_pitch_joint": 0.25,
                ".*_ankle_roll_joint": 0.25,
            },
            dynamic_friction={
                ".*_ankle_pitch_joint": 0.2,
                ".*_ankle_roll_joint": 0.2,
            },
            action_scale_factor=0.25,
        ),
        "waist": ScaledImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
            joint_effort_limit={
                "waist_yaw_joint": 200.0,
                "waist_roll_joint": 42.0,
                "waist_pitch_joint": 105.0,
            },
            joint_velocity_limit={
                "waist_yaw_joint": 12.042771838760874,
                "waist_roll_joint": 22.7,
                "waist_pitch_joint": 9.24785,
            },
            stiffness={
                "waist_yaw_joint": 85.0,
                "waist_roll_joint": 50.0,
                "waist_pitch_joint": 50.0,
            },
            damping={
                "waist_yaw_joint": 3.0,
                "waist_roll_joint": 2.0,
                "waist_pitch_joint": 2.0,
            },
            armature={
                "waist_yaw_joint": ARMATURE_PFP_93_65,
                "waist_roll_joint": ARMATURE_PFP_78_58 * 1.21,
                "waist_pitch_joint": ARMATURE_PFP_78_58 * 7.3,
            },
            friction={
                "waist_yaw_joint": 0.15,
                "waist_roll_joint": 0.15,
                "waist_pitch_joint": 0.15,
            },
            dynamic_friction={
                "waist_yaw_joint": 0.1,
                "waist_roll_joint": 0.1,
                "waist_pitch_joint": 0.1,
            },
            action_scale_factor=0.25,
        ),
        "arms": ScaledImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            joint_effort_limit={
                ".*_shoulder_pitch_joint": 60.0,
                ".*_shoulder_roll_joint": 60.0,
                ".*_shoulder_yaw_joint": 24.0,
                ".*_elbow_joint": 24.0,
                ".*_wrist_roll_joint": 24.0,
                ".*_wrist_pitch_joint": 6.0,
                ".*_wrist_yaw_joint": 6.0,
            },
            joint_velocity_limit={
                ".*_shoulder_pitch_joint": 13.613568165555769,
                ".*_shoulder_roll_joint": 13.613568165555769,
                ".*_shoulder_yaw_joint": 15.707963267948966,
                ".*_elbow_joint": 15.707963267948966,
                ".*_wrist_roll_joint": 15.707963267948966,
                ".*_wrist_pitch_joint": 12.775810124598491,
                ".*_wrist_yaw_joint": 12.775810124598491,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 40.0,
                ".*_shoulder_roll_joint": 40.0,
                ".*_shoulder_yaw_joint": 30.0,
                ".*_elbow_joint": 30.0,
                ".*_wrist_roll_joint": 30.0,
                ".*_wrist_pitch_joint": 20.0,
                ".*_wrist_yaw_joint": 20.0,
            },
            damping={
                ".*_shoulder_pitch_joint": 3.0,
                ".*_shoulder_roll_joint": 3.0,
                ".*_shoulder_yaw_joint": 2.0,
                ".*_elbow_joint": 2.0,
                ".*_wrist_roll_joint": 2.0,
                ".*_wrist_pitch_joint": 2.0,
                ".*_wrist_yaw_joint": 2.0,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_PFP_78_58,
                ".*_shoulder_roll_joint": ARMATURE_PFP_78_58,
                ".*_shoulder_yaw_joint": ARMATURE_PFP_59_60,
                ".*_elbow_joint": ARMATURE_PFP_59_60,
                ".*_wrist_roll_joint": ARMATURE_PFP_59_60,
                ".*_wrist_pitch_joint": ARMATURE_PFP_41_48,
                ".*_wrist_yaw_joint": ARMATURE_PFP_41_48,
            },
            friction={
                ".*_shoulder_pitch_joint": 0.1,
                ".*_shoulder_roll_joint": 0.1,
                ".*_shoulder_yaw_joint": 0.1,
                ".*_elbow_joint": 0.1,
                ".*_wrist_roll_joint": 0.1,
                ".*_wrist_pitch_joint": 0.1,
                ".*_wrist_yaw_joint": 0.1,
            },
            dynamic_friction={
                ".*_shoulder_pitch_joint": 0.1,
                ".*_shoulder_roll_joint": 0.1,
                ".*_shoulder_yaw_joint": 0.1,
                ".*_elbow_joint": 0.1,
                ".*_wrist_roll_joint": 0.1,
                ".*_wrist_pitch_joint": 0.1,
                ".*_wrist_yaw_joint": 0.1,
            },
            action_scale_factor=0.25,
        ),
    },
)


def _lookup(table: dict | float, name: str) -> float:
    if not isinstance(table, dict):
        return float(table)
    for pattern, value in table.items():
        if re.fullmatch(pattern, name):
            return float(value)
    raise KeyError(name)


A3U_ACTION_SCALE = {}
JOINT_LIMITS = {}
for _actuator in A3U_CFG.actuators.values():
    for _joint in JOINT_ORDER:
        if not any(re.fullmatch(_pattern, _joint) for _pattern in _actuator.joint_names_expr):
            continue
        _effort = _lookup(_actuator.joint_effort_limit, _joint)
        _stiffness = _lookup(_actuator.stiffness, _joint)
        JOINT_LIMITS[_joint] = (_effort, _lookup(_actuator.joint_velocity_limit, _joint))
        A3U_ACTION_SCALE[_joint] = _actuator.action_scale_factor * _effort / _stiffness

_missing = [name for name in JOINT_ORDER if name not in A3U_ACTION_SCALE]
if _missing:
    raise RuntimeError(f"A3U actuators do not cover: {_missing}")
