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
        # PD 参数基于 URDF 下游等效惯量 I_eff (含 armature=0.03) 反推：
        #   kp = I_eff * wn**2,  kd = 2 * zeta * sqrt(kp * I_eff)
        # 目标 zeta ≈ 0.78~0.85（略欠临界以保留接触柔顺），wn 按惯量分档 10~33 rad/s。
        "hips_knees": SmoothIdealPDActuatorCfg(
            # 电机参数: rotor_inertia=197 kg·mm², 减速比 N=18
            #   -> armature = 1.97e-4 * 18**2 = 0.0638 kg·m² (输出端)
            #   peak torque=130 Nm (原 140 超限, 下调到 100 留 23% 余量)
            #   peak speed=140 RPM ≈ 14.66 rad/s
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_pitch_joint": 100.0,
                ".*_hip_roll_joint": 100.0,
                ".*_knee_joint": 100.0,
            },
            velocity_limit_sim={
                ".*_hip_pitch_joint": 14.0,
                ".*_hip_roll_joint": 14.0,
                ".*_knee_joint": 14.0,
            },
            stiffness={
                ".*_hip_pitch_joint": 140,  # I_eff≈0.984, wn≈11.9, zeta≈0.77
                ".*_hip_roll_joint": 140,   # I_eff≈1.024, wn≈11.7, zeta≈0.75
                ".*_knee_joint": 150,       # I_eff≈0.174, wn≈29.4, zeta≈0.80
            },
            damping={
                ".*_hip_pitch_joint": 18.0,
                ".*_hip_roll_joint": 18.0,
                ".*_knee_joint": 8.2,
            },
            armature=0.0638,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.01, 0.01),
        ),
        "hip_yaw": SmoothIdealPDActuatorCfg(
            # 电机参数 (与 waist_yaw 同款): rotor_inertia=63 kg·mm², N=30.25
            #   -> armature = 6.3e-5 * 30.25**2 = 0.0577 kg·m² (输出端)
            #   peak torque=70 Nm (原 80 超限, 下调到 60 留 14% 余量)
            #   peak speed=128 RPM ≈ 13.4 rad/s
            # I_eff≈0.138, wn≈19.0, zeta≈0.80
            joint_names_expr=[".*_hip_yaw_joint"],
            effort_limit_sim=60.0,
            velocity_limit_sim=13.4,
            stiffness=50,
            damping=4.2,
            armature=0.0577,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.01, 0.01),
        ),
        # 注意: 真机踝关节为两电机并联闭链机构 (见 mjcf/*_ankle_parallel_kinematics.xml
        # 与部署端 Controllers/close_chain_mapping.cpp::makeMirax21AnkleParallelParams)。
        # Isaac 仿真用串联 pitch/roll 虚拟关节, 需把两电机 armature 经 Jacobian 投影到关节空间:
        #   M_joint = J_J2M^T · diag(0.0324, 0.0324) · J_J2M
        # 零位数值求解 (与 ParallelJacobianTibiaMount 完全一致):
        #   J_J2M = [[ 1.487, -0.897],
        #            [-1.488, -0.898]]
        #   -> M_joint = diag(0.1434, 0.0522)  (耦合项 ~8e-5, 忽略)
        # 单台电机规格: rotor=25 kg·mm², N=36 -> 输出端 arm=0.0324
        #   peak torque=75 Nm, peak speed ≈ 12.25 rad/s
        "ankle_pitch": SmoothIdealPDActuatorCfg(
            # I_eff ≈ 0.008 + 0.1434 = 0.151, wn≈13.7, zeta≈0.85
            joint_names_expr=[".*_ankle_pitch_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=12.0,
            stiffness=28.5,
            damping=3.5,
            armature=0.1434,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.02, 0.02),
        ),
        "ankle_roll": SmoothIdealPDActuatorCfg(
            # I_eff ≈ 0.002 + 0.0522 = 0.054, wn≈22.9, zeta≈0.85
            joint_names_expr=[".*_ankle_roll_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=12.0,
            stiffness=28.5,
            damping=2.1,
            armature=0.0522,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.02, 0.02),
        ),
        "waist_yaw": SmoothIdealPDActuatorCfg(
            # 电机参数 (与 hip_yaw 同款): rotor_inertia=63 kg·mm², N=30.25
            #   -> armature = 0.0577 kg·m² (输出端)
            #   peak torque=70 Nm (原 80 超限, 下调到 60), peak speed ≈ 13.4 rad/s
            # I_eff≈0.518, wn≈10.8, zeta≈0.80
            joint_names_expr=["waist_yaw_joint"],
            effort_limit_sim=60.0,
            velocity_limit_sim=13.4,
            stiffness=60,
            damping=9.0,
            armature=0.0577,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.02, 0.02),
        ),
        # 注意: 真机 waist_roll + torso_pitch 为两电机并联闭链机构 (见
        # mjcf/waist_parallel_kinematics.xml 与 close_chain_mapping.cpp::
        # makeMirax21WaistParallelParams)。Isaac 仿真用串联虚拟关节, 需把两电机
        # armature 经 Jacobian 投影到关节空间。零位 (q_pitch=0, q_roll=0) 数值求解:
        #   J_J2M = [[ 2.175, 1.320],
        #            [-2.175, 1.320]]
        #   -> M_joint = diag(0.3066, 0.1130)  (耦合 ~0, 完美解耦)
        # 单台电机 (与 ankle 同款): rotor=25 kg·mm², N=36 -> 输出端 arm=0.0324
        #   peak torque=75 Nm, peak speed ≈ 12.25 rad/s
        "waist_roll": SmoothIdealPDActuatorCfg(
            # I_eff ≈ 0.50 + 0.113 = 0.613, wn≈9.9, zeta≈0.80
            joint_names_expr=["waist_roll_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=12.0,
            stiffness=60,
            damping=9.7,
            armature=0.113,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.02, 0.02),
        ),
        "torso_pitch": SmoothIdealPDActuatorCfg(
            # I_eff ≈ 0.50 + 0.307 = 0.807, wn≈8.6, zeta≈0.80
            joint_names_expr=["torso_pitch_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=12.0,
            stiffness=60,
            damping=11.1,
            armature=0.307,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.02, 0.02),
        ),
        "arms": SmoothIdealPDActuatorCfg(
            # 电机参数: rotor_inertia=18 kg·mm², 减速比 N=36
            #   -> armature = 1.8e-5 * 36**2 = 0.0233 kg·m² (输出端)
            #   peak torque = 36 Nm, peak speed = 89 RPM ≈ 9.3 rad/s
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_pitch_joint",
                ".*_elbow_yaw_joint",
                ".*_wist_roll_joint",
            ],
            effort_limit_sim=25.0,
            velocity_limit_sim=9.3,
            stiffness={
                ".*_shoulder_pitch_joint": 40,      # I_eff≈0.363, wn≈10.5, zeta≈0.79
                ".*_shoulder_roll_joint": 40,       # I_eff≈0.423, wn≈9.7,  zeta≈0.79
                ".*_shoulder_yaw_joint": 20,        # I_eff≈0.043, wn≈21.5, zeta≈0.86
                ".*_elbow_pitch_joint": 20,         # I_eff≈0.073, wn≈16.5, zeta≈0.83
                ".*_elbow_yaw_joint": 14.25,        # I_eff≈0.031, wn≈21.3, zeta≈0.94
                ".*_wist_roll_joint": 14.25,        # I_eff≈0.026, wn≈23.3, zeta≈0.96
            },
            damping={
                ".*_shoulder_pitch_joint": 6.0,
                ".*_shoulder_roll_joint": 6.5,
                ".*_shoulder_yaw_joint": 1.6,
                ".*_elbow_pitch_joint": 2.0,
                ".*_elbow_yaw_joint": 1.25,
                ".*_wist_roll_joint": 1.2,
            },
            armature=0.0233,
            min_delay_sec=0.001,
            max_delay_sec=0.005,
            control_period=0.005,
            noise_range=(-0.01, 0.01),
        ),
        "head": SmoothIdealPDActuatorCfg(
            # 同手臂同款电机: armature=0.0233, peak speed ≈ 9.3 rad/s
            # I_eff≈0.027, wn≈22.8, zeta≈0.87
            joint_names_expr=[
                "head_yaw_joint",
                "head_pitch_joint",
            ],
            effort_limit_sim=25,
            velocity_limit_sim=9.3,
            stiffness=14.25,
            damping=1.1,
            armature=0.0233,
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
