"""A3U 29-DOF training articulation. Kp/Kd match sonic_for_a3 a3_024."""
from copy import deepcopy
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from whole_body_tracking.assets import ASSET_DIR
from whole_body_tracking.robots.mirax2_1 import MIRAX2_1_CYLINDER_CFG

# Effort (Nm) and velocity (rad/s), copied from a3u_t3d0_collision_opt.urdf.
JOINT_LIMITS = {
    "waist_yaw_joint": (220.0, 12.042771838760874),
    "waist_roll_joint": (46.0, 22.7),
    "waist_pitch_joint": (118.0, 9.24785),
    "left_shoulder_pitch_joint": (60.0, 13.613568165555769),
    "left_shoulder_roll_joint": (60.0, 13.613568165555769),
    "left_shoulder_yaw_joint": (24.0, 15.707963267948966),
    "left_elbow_joint": (24.0, 15.707963267948966),
    "left_wrist_roll_joint": (24.0, 15.707963267948966),
    "left_wrist_pitch_joint": (6.0, 12.775810124598491),
    "left_wrist_yaw_joint": (6.0, 12.775810124598491),
    "right_shoulder_pitch_joint": (60.0, 13.613568165555769),
    "right_shoulder_roll_joint": (60.0, 13.613568165555769),
    "right_shoulder_yaw_joint": (24.0, 15.707963267948966),
    "right_elbow_joint": (24.0, 15.707963267948966),
    "right_wrist_roll_joint": (24.0, 15.707963267948966),
    "right_wrist_pitch_joint": (6.0, 12.775810124598491),
    "right_wrist_yaw_joint": (6.0, 12.775810124598491),
    "left_hip_pitch_joint": (220.0, 12.042771838760874),
    "left_hip_roll_joint": (220.0, 12.042771838760874),
    "left_hip_yaw_joint": (220.0, 12.042771838760874),
    "left_knee_joint": (320.0, 14.660765716752367),
    "left_ankle_pitch_joint": (118.2, 10.8),
    "left_ankle_roll_joint": (54.75, 19.37),
    "right_hip_pitch_joint": (220.0, 12.042771838760874),
    "right_hip_roll_joint": (220.0, 12.042771838760874),
    "right_hip_yaw_joint": (220.0, 12.042771838760874),
    "right_knee_joint": (320.0, 14.660765716752367),
    "right_ankle_pitch_joint": (118.2, 10.8),
    "right_ankle_roll_joint": (54.75, 19.37),
}

A3U_CFG = deepcopy(MIRAX2_1_CYLINDER_CFG)
A3U_CFG.spawn.usd_path = f"{ASSET_DIR}/a3_ultra_description/usd/a3u_29dof.usd"
# Training must detect non-adjacent self-hits. Keep URDF cylinders; do not convert to capsules.
A3U_CFG.spawn.articulation_props = [
    PhysxArticulationCfg(
        enabled_self_collisions=True,
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=4,
    ),
    NewtonArticulationCfg(self_collision_enabled=True),
]
# Explicit ordering is shared across Newton and PhysX; native PhysX traversal differs.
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
A3U_CFG.joint_ordering = JOINT_ORDER
A3U_CFG.body_ordering = BODY_ORDER
A3U_CFG.init_state.pos = (0.0, 0.0, 0.95)
A3U_CFG.init_state.joint_pos = {".*": 0.0}
A3U_CFG.actuators = {}
A3U_ACTION_SCALE = {}
# Kp/Kd follow sonic_for_a3 A3_024_CYLINDER_CFG. Armature and the action-scale
# factor stay on the previous per-group values.
for name, (effort, velocity) in JOINT_LIMITS.items():
    if "hip_roll" in name:
        kp, kd, armature, factor = 120.0, 4.0, 0.0638, 0.35
    elif "hip_pitch" in name or "hip_yaw" in name:
        kp, kd, armature, factor = 80.0, 3.0, 0.0638, 0.35
    elif "knee" in name:
        kp, kd, armature, factor = 250.0, 8.0, 0.0638, 0.35
    elif "ankle" in name:
        kp, kd, armature, factor = 60.0, 1.2, 0.1434, 0.25
    elif "waist_yaw" in name:
        kp, kd, armature, factor = 85.0, 3.0, 0.0577, 0.25
    elif "waist" in name:
        kp, kd, armature, factor = 50.0, 2.0, 0.113, 0.25
    elif "shoulder_pitch" in name or "shoulder_roll" in name:
        kp, kd, armature, factor = 40.0, 3.0, 0.0233, 0.25
    elif "shoulder_yaw" in name or "elbow" in name or "wrist_roll" in name:
        kp, kd, armature, factor = 30.0, 2.0, 0.0233, 0.25
    else:
        kp, kd, armature, factor = 20.0, 2.0, 0.0233, 0.25
    A3U_CFG.actuators[name] = IdealPDActuatorCfg(
        joint_names_expr=[name], joint_effort_limit=effort,
        joint_velocity_limit=velocity, stiffness=kp, damping=kd, armature=armature,
    )
    A3U_ACTION_SCALE[name] = factor * effort / kp
