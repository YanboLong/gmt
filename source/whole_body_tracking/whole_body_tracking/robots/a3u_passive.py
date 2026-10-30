"""Shared A3U articulation with four unactuated foot spring coordinates.

The MJCF-imported USD supplies native passive stiffness and damping. PD gains
stay zero on these joints: adding the same gains here would double the spring.
All A3U tasks use this asset; a3u.A3U_CFG remains the historical rigid-foot preset.
"""

from isaaclab.actuators import ImplicitActuatorCfg

from whole_body_tracking.assets import ASSET_DIR
from .a3u import A3U_CFG, BODY_ORDER, JOINT_ORDER

PASSIVE_JOINT_NAMES = [
    "left_foot_forefoot_joint",
    "left_foot_toe_joint",
    "right_foot_forefoot_joint",
    "right_foot_toe_joint",
]
PASSIVE_BODY_NAMES = [name.replace("_joint", "_Link") for name in PASSIVE_JOINT_NAMES]
SIM_JOINT_ORDER = [*JOINT_ORDER, *PASSIVE_JOINT_NAMES]
SIM_BODY_ORDER = [*BODY_ORDER, *PASSIVE_BODY_NAMES]
PASSIVE_ASSET_DIR = f"{ASSET_DIR}/a3_ultra_passive_feet"
PASSIVE_MJCF = f"{PASSIVE_ASSET_DIR}/mjcf/a3u_29dof.xml"

A3U_PASSIVE_CFG = A3U_CFG.copy()
A3U_PASSIVE_CFG.spawn.usd_path = f"{PASSIVE_ASSET_DIR}/usd/a3u_29dof_mjcf/a3u_29dof.usda"
A3U_PASSIVE_CFG.spawn.variants = {"Physics": "mujoco"}
A3U_PASSIVE_CFG.joint_ordering = SIM_JOINT_ORDER
A3U_PASSIVE_CFG.body_ordering = SIM_BODY_ORDER
A3U_PASSIVE_CFG.init_state.joint_pos.update({name: 0.0 for name in PASSIVE_JOINT_NAMES})
A3U_PASSIVE_CFG.actuators["passive_foot_springs"] = ImplicitActuatorCfg(
    joint_names_expr=PASSIVE_JOINT_NAMES,
    joint_effort_limit={".*_foot_forefoot_joint": 400.0, ".*_foot_toe_joint": 100.0},
    joint_velocity_limit=20.0,
    stiffness=0.0,
    damping=0.0,
    armature={".*_foot_forefoot_joint": 1.0e-4, ".*_foot_toe_joint": 3.0e-5},
    friction=0.0,
    dynamic_friction=0.0,
)
