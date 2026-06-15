from isaaclab.utils import configclass

from whole_body_tracking.robots.mirax2_1 import MIRAX2_1_ACTION_SCALE, MIRAX2_1_CYLINDER_CFG
from whole_body_tracking.tasks.tracking.config.g1.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.mirax2_1_tracking_env_cfg import TrackingEnvCfg
from whole_body_tracking.tasks.tracking.mirax2_1_dancing_env_cfg import DancingEnvCfg

@configclass
class MIRAX2_1_FlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = MIRAX2_1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = MIRAX2_1_ACTION_SCALE
        self.commands.motion.anchor_body_name = "torso_pitch_link"
        self.commands.motion.body_names = [
            "base_link",
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_roll_link",
            "torso_pitch_link",
            "left_shoulder_roll_link",
            "left_elbow_pitch_link",
            "left_wist_roll_link",
            "right_shoulder_roll_link",
            "right_elbow_pitch_link",
            "right_wist_roll_link",
            "head_pitch_link",
        ]


@configclass
class MIRAX2_1_FlatWoStateEstimationEnvCfg(MIRAX2_1_FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class MIRAX2_1_FlatLowFreqEnvCfg(MIRAX2_1_FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.decimation = round(self.decimation / LOW_FREQ_SCALE)
        self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE


@configclass
class MIRAX2_1_FlatDancingEnvCfg(DancingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = MIRAX2_1_CYLINDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = MIRAX2_1_ACTION_SCALE
        self.commands.motion.anchor_body_name = "torso_pitch_link"
        self.commands.motion.body_names = [
            "base_link",
            "left_hip_roll_link",
            "left_knee_link",
            "left_ankle_roll_link",
            "right_hip_roll_link",
            "right_knee_link",
            "right_ankle_roll_link",
            "torso_pitch_link",
            "left_shoulder_roll_link",
            "left_elbow_pitch_link",
            "left_wist_roll_link",
            "right_shoulder_roll_link",
            "right_elbow_pitch_link",
            "right_wist_roll_link",
            "head_pitch_link",
        ]


