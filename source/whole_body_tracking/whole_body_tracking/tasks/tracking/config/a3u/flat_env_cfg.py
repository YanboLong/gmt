"""A3U adaptation of MIRAX Sonic with a named 14-body reference motion."""
import importlib
import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from whole_body_tracking.robots.a3u import A3U_CFG, A3U_ACTION_SCALE, JOINT_LIMITS
from whole_body_tracking.tasks.tracking.mirax2_1_tracking_env_cfg import TrackingEnvCfg

SonicBase = importlib.import_module(
    "whole_body_tracking.tasks.tracking.config.mirax2 1.agents.rsl_rl_ppo_cfg"
).MIRAX2_1_FlatSonicPPORunnerCfg

BODY_NAMES = [
    "pelvis_link", "left_hip_roll_Link", "left_knee_Link", "left_ankle_roll_Link",
    "right_hip_roll_Link", "right_knee_Link", "right_ankle_roll_Link", "torso_Link",
    "left_shoulder_roll_Link", "left_elbow_Link", "left_wrist_yaw_Link",
    "right_shoulder_roll_Link", "right_elbow_Link", "right_wrist_yaw_Link",
]
HANDS = ["left_wrist_yaw_Link", "right_wrist_yaw_Link"]
FEET = ["left_ankle_roll_Link", "right_ankle_roll_Link"]

@configclass
class A3UFlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.25))
        self.scene.robot = A3U_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = A3U_ACTION_SCALE
        self.commands.motion.anchor_body_name = "torso_Link"
        self.commands.motion.body_names = BODY_NAMES.copy()
        self.commands.motion.debug_vis = False
        self.events.add_base_mass.params["asset_cfg"].body_names = ["torso_Link"]
        self.events.base_com.params["asset_cfg"].body_names = ["torso_Link"]
        self.events.add_hand_mass.params["asset_cfg"].body_names = HANDS.copy()
        # Small A3U wrists must retain positive mass under randomization.
        self.events.add_hand_mass.params["mass_distribution_params"] = (0.9, 1.1)
        self.events.add_hand_mass.params["operation"] = "scale"
        self.events.hand_com.params["asset_cfg"].body_names = HANDS.copy()
        self.events.hand_com.params["com_range"] = {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.02, 0.02)}
        arms = [n for n in JOINT_LIMITS if any(k in n for k in ("shoulder", "elbow", "wrist"))]
        self.events.rand_joint_friction_arms_head.params["asset_cfg"].joint_names = arms
        self.events.rand_joint_friction_non_arm.params["asset_cfg"].joint_names = [n for n in JOINT_LIMITS if n not in arms]
        self.rewards.tracking_vr_5point_local.params["body_names"] = HANDS + FEET
        self.rewards.tracking_vr_5point_local.params["body_offsets"] = [[0.0, 0.0, 0.0] for _ in range(4)]
        self.rewards.anti_shake_ang_vel.params["body_names"] = HANDS.copy()
        allowed = HANDS + FEET + ["left_elbow_Link", "right_elbow_Link"]
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ["^" + "".join(f"(?!{n}$)" for n in allowed) + ".+$"]
        self.terminations.foot_body_pos.params["body_names"] = FEET.copy()

    def play_mode(self):
        super().play_mode()
        from isaaclab_visualizers.kit import KitVisualizerCfg

        # The reference travels over 17 m; keep the robot visible after motion resampling.
        self.sim.default_visualizer_cfg = KitVisualizerCfg(
            origin_type="asset", origin_track_path="robot",
            eye=(2.5, 2.5, 1.3), lookat=(0.0, 0.0, -0.2),
        )

@configclass
class A3USonicPPORunnerCfg(SonicBase):
    experiment_name = "A3U_flat_sonic"
