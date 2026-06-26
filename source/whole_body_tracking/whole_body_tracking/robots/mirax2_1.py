import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

from whole_body_tracking.assets import ASSET_DIR
from whole_body_tracking.robots.actuator import MiraxImplicitActuatorCfg, SmoothIdealPDActuatorCfg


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
        "hips_knees": MiraxImplicitActuatorCfg(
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
                ".*_hip_pitch_joint": 120.0,
                ".*_hip_roll_joint": 120.0,
                ".*_knee_joint": 120.0,
            },
            velocity_limit_sim={
                ".*_hip_pitch_joint": 12.0,
                ".*_hip_roll_joint": 12.0,
                ".*_knee_joint": 12.0,
            },
            stiffness={
                ".*_hip_pitch_joint": 120,  # I_eff≈0.984, wn≈11.9, zeta≈0.77
                ".*_hip_roll_joint": 120,   # I_eff≈1.024, wn≈11.7, zeta≈0.75
                ".*_knee_joint": 120,       # I_eff≈0.174, wn≈29.4, zeta≈0.80
            },
            damping={
                ".*_hip_pitch_joint": 8.0,
                ".*_hip_roll_joint": 8.0,
                ".*_knee_joint": 8.0,
            },
            armature=0.0638,
            action_scale_factor=0.25,
        ),
        "hip_yaw": MiraxImplicitActuatorCfg(
            # 电机参数 (与 waist_yaw 同款): rotor_inertia=63 kg·mm², N=30.25
            #   -> armature = 6.3e-5 * 30.25**2 = 0.0577 kg·m² (输出端)
            #   peak torque=70 Nm (原 80 超限, 下调到 60 留 14% 余量)
            #   peak speed=128 RPM ≈ 13.4 rad/s
            # I_eff≈0.138, wn≈19.0, zeta≈0.80
            joint_names_expr=[".*_hip_yaw_joint"],
            effort_limit_sim=60.0,
            velocity_limit_sim=12,
            stiffness=60,
            damping=4.0,
            armature=0.0577,
            action_scale_factor=0.25,
        ),

        "ankle_pitch_roll": SmoothIdealPDActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=8.0,
            
            stiffness=30,
            damping=3,
            armature=0.1434,

            control_period=0.005,
            noise_range=(-0.03, 0.03),
            min_delay_sec=0.001,
            max_delay_sec=0.01,
            action_scale_factor=0.25,

            # Stribeck 关节摩擦（并联踝 + 鱼眼轴承，按实测扭矩-速度曲线标定）
            stribeck_static_friction=5.0,    # τ_s [Nm] 空载静摩擦
            stribeck_coulomb_friction=0.5,   # τ_c [Nm] 空载库仑摩擦
            stribeck_viscous_friction=0.05,  # b   [Nm·s/rad]
            stribeck_velocity=0.5,           # v_s [rad/s]
            stribeck_exponent=2.0,           # δ
            stribeck_vel_smoothing=0.02,     # v_ε [rad/s]
            # 着地支撑相鱼眼轴承"卡"：摩擦随承载(电机扭矩)抬升
            friction_load_gain=0.03,         # μ_load：每 1 Nm 承载 +0.08 Nm 干摩擦
            friction_rand_range=(0.5, 1.5),  # 域随机化 ±20%
        ),
        # "ankle_pitch": ImplicitActuatorCfg(
        #     # I_eff ≈ 0.008 + 0.1434 = 0.151, wn≈13.7, zeta≈0.85
        #     joint_names_expr=[".*_ankle_pitch_joint"],
        #     effort_limit_sim=40.0,
        #     velocity_limit_sim=37.0,
        #     stiffness=30,
        #     damping=3,
        #     armature=0.1434,
        # ),
        # "ankle_roll": ImplicitActuatorCfg(
        #     # I_eff ≈ 0.002 + 0.0522 = 0.054, wn≈22.9, zeta≈0.85
        #     joint_names_expr=[".*_ankle_roll_joint"],
        #     effort_limit_sim=40.0,
        #     velocity_limit_sim=37.0,
        #     stiffness=30,
        #     damping=3,
        #     armature=0.0522,
        # ),
        "waist_yaw": MiraxImplicitActuatorCfg(
            # 电机参数 (与 hip_yaw 同款): rotor_inertia=63 kg·mm², N=30.25
            #   -> armature = 0.0577 kg·m² (输出端)
            #   peak torque=70 Nm (原 80 超限, 下调到 60), peak speed ≈ 13.4 rad/s
            # I_eff≈0.518, wn≈10.8, zeta≈0.80
            joint_names_expr=["waist_yaw_joint"],
            effort_limit_sim=60.0,
            velocity_limit_sim=12,
            stiffness=60,
            damping=4.0,
            armature=0.0577,
            action_scale_factor=0.3,
        ),
        
        "waist_roll_pitch": SmoothIdealPDActuatorCfg(
            joint_names_expr=["waist_roll_joint", "torso_pitch_joint"],
            effort_limit_sim=40.0,
            velocity_limit_sim=12.0,
            
            stiffness=60,
            damping=6.0,
            armature=0.113,

            control_period=0.005,
            noise_range=(-0.03, 0.03),
            min_delay_sec=0.001,
            max_delay_sec=0.01,
            action_scale_factor=0.25,
        ),

        # "waist_roll": ImplicitActuatorCfg(
        #     # I_eff ≈ 0.50 + 0.113 = 0.613, wn≈9.9, zeta≈0.80
        #     joint_names_expr=["waist_roll_joint"],
        #     effort_limit_sim=40.0,
        #     velocity_limit_sim=37.0,
        #     stiffness=60,
        #     damping=6.0,
        #     armature=0.113,
        # ),
        # "torso_pitch": ImplicitActuatorCfg(
        #     # I_eff ≈ 0.50 + 0.307 = 0.807, wn≈8.6, zeta≈0.80
        #     joint_names_expr=["torso_pitch_joint"],
        #     effort_limit_sim=40.0,
        #     velocity_limit_sim=37.0,
        #     stiffness=60,
        #     damping=6.0,
        #     armature=0.307,
        # ),

        "arms": MiraxImplicitActuatorCfg(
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
            velocity_limit_sim=12,
            stiffness={
                ".*_shoulder_pitch_joint": 40,      # I_eff≈0.363, wn≈10.5, zeta≈0.79
                ".*_shoulder_roll_joint": 40,       # I_eff≈0.423, wn≈9.7,  zeta≈0.79
                ".*_shoulder_yaw_joint": 20,        # I_eff≈0.043, wn≈21.5, zeta≈0.86
                ".*_elbow_pitch_joint": 20,         # I_eff≈0.073, wn≈16.5, zeta≈0.83
                ".*_elbow_yaw_joint": 14.25,        # I_eff≈0.031, wn≈21.3, zeta≈0.94
                ".*_wist_roll_joint": 14.25,        # I_eff≈0.026, wn≈23.3, zeta≈0.96
            },
            damping={
                ".*_shoulder_pitch_joint": 4.0,
                ".*_shoulder_roll_joint": 4.0,
                ".*_shoulder_yaw_joint": 2.0,
                ".*_elbow_pitch_joint": 2.0,
                ".*_elbow_yaw_joint": 1.0,
                ".*_wist_roll_joint": 1.0,
            },
            armature=0.0233,
            action_scale_factor=0.25,
        ),
        "head": MiraxImplicitActuatorCfg(
            # 同手臂同款电机: armature=0.0233, peak speed ≈ 9.3 rad/s
            # I_eff≈0.027, wn≈22.8, zeta≈0.87
            joint_names_expr=[
                "head_yaw_joint",
                "head_pitch_joint",
            ],
            effort_limit_sim=25,
            velocity_limit_sim=12,
            stiffness=14.25,
            damping=1.1,
            armature=0.0233,
            action_scale_factor=0.25,
        ),
    },
)

MIRAX2_1_ACTION_SCALE = {}
for a in MIRAX2_1_CYLINDER_CFG.actuators.values():
    e = a.effort_limit_sim
    s = a.stiffness
    a_scale = a.action_scale_factor
    names = a.joint_names_expr
    if not isinstance(e, dict):
        e = {n: e for n in names}
    if not isinstance(s, dict):
        s = {n: s for n in names}
    for n in names:
        if n in e and n in s and s[n]:
            MIRAX2_1_ACTION_SCALE[n] = a_scale * e[n] / s[n]
