#!/usr/bin/env python3
"""MuJoCo sim2sim：用 ONNX 策略跟踪一条动作，并显示参考动作虚影。

观测与 A3U / MIRAX2.1 的 Sonic policy 组一致：10 帧本体历史接当前帧加未来 9 帧命令。
``policy.onnx`` 内部带观测归一化。若传入的是分段图 ``gmt_decoder.onnx``，
会在同目录寻找 ``gmt_encoder.onnx``；分段图不含归一化。
G1 的 ``Tracking-Flat-G1`` 观测不是这套 Sonic 布局，不能直接拿那份策略来跑。

操作：
  Space  暂停 / 继续
  R      从当前片段第 0 帧重新开始
  ]      下一条（``--motion`` 是目录时）
  [      上一条

示例::

  python scripts/sim2sim_mujoco.py \\
    --robot a3u \\
    --onnx logs/rsl_rl/a3u_flat_sonic/<run>/exported/policy.onnx \\
    --motion ~/Data/bones-seed-half/210531/walk_forward_amateur_002__A001_M.npz
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "source" / "whole_body_tracking"))

from whole_body_tracking.utils.helpers import as_xyzw_quats, npz_scalar  # noqa: E402
from whole_body_tracking.utils.motion_data import load_motion_arrays  # noqa: E402

ASSET = REPO_ROOT / "source/whole_body_tracking/whole_body_tracking/assets"
POLICY_DT = 0.02
SIM_DT = 0.002
DECIMATION = int(round(POLICY_DT / SIM_DT))
HISTORY_LENGTH = 10
CMD_WINDOW = 10
ACTION_CLIP = 20.0
GHOST_TINT = np.array([0.15, 0.45, 1.0], dtype=np.float32)

A3U_JOINTS = (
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
)
A3U_BODIES = (
    "pelvis_link",
    "left_hip_roll_Link",
    "left_knee_Link",
    "left_ankle_roll_Link",
    "right_hip_roll_Link",
    "right_knee_Link",
    "right_ankle_roll_Link",
    "torso_Link",
    "left_shoulder_roll_Link",
    "left_elbow_Link",
    "left_wrist_yaw_Link",
    "right_shoulder_roll_Link",
    "right_elbow_Link",
    "right_wrist_yaw_Link",
)
MIRAX_JOINTS = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "torso_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "head_yaw_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "head_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "right_elbow_yaw_joint",
    "left_wist_roll_joint",
    "right_wist_roll_joint",
)
MIRAX_BODIES = (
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
)
# 没有 body_names 的旧动作按这个整机顺序存了 30 个刚体，跟踪刚体从里面按下标取。
MIRAX_ALL_BODIES = (
    "base_link",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_roll_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_pitch_link",
    "left_knee_link",
    "right_knee_link",
    "head_yaw_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "head_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_elbow_pitch_link",
    "right_elbow_pitch_link",
    "left_elbow_yaw_link",
    "right_elbow_yaw_link",
    "left_wist_roll_link",
    "right_wist_roll_link",
)
G1_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
G1_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


@dataclass(frozen=True)
class GainRule:
    pattern: str
    kp: float
    kd: float
    effort: float
    scale: float


def _g1_pd() -> list[GainRule]:
    natural = 10 * 2.0 * np.pi
    zeta = 2.0
    arms = {
        "5020": 0.003609725,
        "7520_14": 0.010177520,
        "7520_22": 0.025101925,
        "4010": 0.00425,
    }
    kp = {k: v * natural**2 for k, v in arms.items()}
    kd = {k: 2.0 * zeta * v * natural for k, v in arms.items()}
    return [
        GainRule(r".*_hip_pitch_joint", kp["7520_14"], kd["7520_14"], 88.0, 0.25 * 88.0 / kp["7520_14"]),
        GainRule(r".*_hip_roll_joint", kp["7520_22"], kd["7520_22"], 139.0, 0.25 * 139.0 / kp["7520_22"]),
        GainRule(r".*_hip_yaw_joint", kp["7520_14"], kd["7520_14"], 88.0, 0.25 * 88.0 / kp["7520_14"]),
        GainRule(r".*_knee_joint", kp["7520_22"], kd["7520_22"], 139.0, 0.25 * 139.0 / kp["7520_22"]),
        GainRule(r".*_ankle_pitch_joint", 2 * kp["5020"], 2 * kd["5020"], 50.0, 0.25 * 50.0 / (2 * kp["5020"])),
        GainRule(r".*_ankle_roll_joint", 2 * kp["5020"], 2 * kd["5020"], 50.0, 0.25 * 50.0 / (2 * kp["5020"])),
        GainRule(r"waist_yaw_joint", kp["7520_14"], kd["7520_14"], 88.0, 0.25 * 88.0 / kp["7520_14"]),
        GainRule(r"waist_roll_joint", 2 * kp["5020"], 2 * kd["5020"], 50.0, 0.25 * 50.0 / (2 * kp["5020"])),
        GainRule(r"waist_pitch_joint", 2 * kp["5020"], 2 * kd["5020"], 50.0, 0.25 * 50.0 / (2 * kp["5020"])),
        GainRule(r".*_shoulder_pitch_joint", kp["5020"], kd["5020"], 25.0, 0.25 * 25.0 / kp["5020"]),
        GainRule(r".*_shoulder_roll_joint", kp["5020"], kd["5020"], 25.0, 0.25 * 25.0 / kp["5020"]),
        GainRule(r".*_shoulder_yaw_joint", kp["5020"], kd["5020"], 25.0, 0.25 * 25.0 / kp["5020"]),
        GainRule(r".*_elbow_joint", kp["5020"], kd["5020"], 25.0, 0.25 * 25.0 / kp["5020"]),
        GainRule(r".*_wrist_roll_joint", kp["5020"], kd["5020"], 25.0, 0.25 * 25.0 / kp["5020"]),
        GainRule(r".*_wrist_pitch_joint", kp["4010"], kd["4010"], 5.0, 0.25 * 5.0 / kp["4010"]),
        GainRule(r".*_wrist_yaw_joint", kp["4010"], kd["4010"], 5.0, 0.25 * 5.0 / kp["4010"]),
    ]


def _match_gain(rules: list[GainRule], name: str) -> GainRule:
    for rule in rules:
        if re.fullmatch(rule.pattern, name):
            return rule
    raise KeyError(f"关节 {name} 没有 PD / action scale")


def _defaults(rules: list[tuple[str, float]], names: tuple[str, ...]) -> np.ndarray:
    values = np.zeros(len(names), dtype=np.float64)
    for i, name in enumerate(names):
        for pattern, value in rules:
            if re.fullmatch(pattern, name):
                values[i] = value
    return values


A3U_GAINS = [
    GainRule(r".*_hip_roll_joint", 120.0, 4.0, 220.0, 0.25 * 220.0 / 120.0),
    GainRule(r".*_hip_pitch_joint", 80.0, 3.0, 220.0, 0.25 * 220.0 / 80.0),
    GainRule(r".*_hip_yaw_joint", 80.0, 3.0, 220.0, 0.25 * 220.0 / 80.0),
    GainRule(r".*_knee_joint", 250.0, 8.0, 300.0, 0.25 * 300.0 / 250.0),
    GainRule(r".*_ankle_pitch_joint", 60.0, 1.2, 118.2, 0.25 * 118.2 / 60.0),
    GainRule(r".*_ankle_roll_joint", 60.0, 1.2, 54.75, 0.25 * 54.75 / 60.0),
    GainRule(r"waist_yaw_joint", 85.0, 3.0, 200.0, 0.25 * 200.0 / 85.0),
    GainRule(r"waist_roll_joint", 50.0, 2.0, 42.0, 0.25 * 42.0 / 50.0),
    GainRule(r"waist_pitch_joint", 50.0, 2.0, 105.0, 0.25 * 105.0 / 50.0),
    GainRule(r".*_shoulder_pitch_joint", 40.0, 3.0, 60.0, 0.25 * 60.0 / 40.0),
    GainRule(r".*_shoulder_roll_joint", 40.0, 3.0, 60.0, 0.25 * 60.0 / 40.0),
    GainRule(r".*_shoulder_yaw_joint", 30.0, 2.0, 24.0, 0.25 * 24.0 / 30.0),
    GainRule(r".*_elbow_joint", 30.0, 2.0, 24.0, 0.25 * 24.0 / 30.0),
    GainRule(r".*_wrist_roll_joint", 30.0, 2.0, 24.0, 0.25 * 24.0 / 30.0),
    GainRule(r".*_wrist_pitch_joint", 20.0, 2.0, 6.0, 0.25 * 6.0 / 20.0),
    GainRule(r".*_wrist_yaw_joint", 20.0, 2.0, 6.0, 0.25 * 6.0 / 20.0),
]
MIRAX_GAINS = [
    GainRule(r".*_hip_pitch_joint", 120.0, 8.0, 120.0, 0.35),
    GainRule(r".*_hip_roll_joint", 120.0, 8.0, 120.0, 0.35),
    GainRule(r".*_hip_yaw_joint", 60.0, 4.0, 60.0, 0.35),
    GainRule(r".*_knee_joint", 120.0, 8.0, 120.0, 0.35),
    GainRule(r".*_ankle_pitch_joint", 30.0, 3.0, 40.0, 0.25 * 40.0 / 30.0),
    GainRule(r".*_ankle_roll_joint", 30.0, 3.0, 40.0, 0.25 * 40.0 / 30.0),
    GainRule(r"waist_yaw_joint", 60.0, 4.0, 60.0, 0.25),
    GainRule(r"waist_roll_joint", 30.0, 4.0, 40.0, 0.25 * 40.0 / 30.0),
    GainRule(r"torso_pitch_joint", 60.0, 6.0, 40.0, 0.25 * 40.0 / 60.0),
    GainRule(r".*_shoulder_pitch_joint", 20.0, 2.0, 25.0, 0.25 * 25.0 / 20.0),
    GainRule(r".*_shoulder_roll_joint", 20.0, 2.0, 25.0, 0.25 * 25.0 / 20.0),
    GainRule(r".*_shoulder_yaw_joint", 10.0, 1.0, 25.0, 0.25 * 25.0 / 10.0),
    GainRule(r".*_elbow_pitch_joint", 20.0, 2.0, 25.0, 0.25 * 25.0 / 20.0),
    GainRule(r".*_elbow_yaw_joint", 10.0, 1.0, 25.0, 0.25 * 25.0 / 10.0),
    GainRule(r".*_wist_roll_joint", 10.0, 1.0, 25.0, 0.25 * 25.0 / 10.0),
    GainRule(r"head_yaw_joint", 10.0, 1.0, 25.0, 0.25 * 25.0 / 10.0),
    GainRule(r"head_pitch_joint", 10.0, 1.0, 25.0, 0.25 * 25.0 / 10.0),
]


@dataclass
class RobotSpec:
    name: str
    mjcf: Path
    root_body: str
    anchor_body: str
    joints: tuple[str, ...]
    bodies: tuple[str, ...]
    gains: list[GainRule]
    default_q: np.ndarray
    all_bodies: tuple[str, ...] | None = None


ROBOTS = {
    "a3u": RobotSpec(
        "a3u",
        ASSET / "a3_ultra_description/mjcf/a3_ultra_t3d0.xml",
        "pelvis_link",
        "torso_Link",
        A3U_JOINTS,
        A3U_BODIES,
        A3U_GAINS,
        _defaults(
            [
                (r".*_hip_pitch_joint", -0.1311),
                (r"left_hip_roll_joint", 0.0056),
                (r"right_hip_roll_joint", -0.0056),
                (r"left_hip_yaw_joint", -0.0348),
                (r"right_hip_yaw_joint", 0.0348),
                (r".*_knee_joint", 0.2468),
                (r".*_ankle_pitch_joint", -0.1204),
                (r"left_ankle_roll_joint", -0.0078),
                (r"right_ankle_roll_joint", 0.0078),
                (r".*_shoulder_pitch_joint", 0.3),
                (r"left_shoulder_roll_joint", 0.12),
                (r"right_shoulder_roll_joint", -0.12),
                (r".*_elbow_joint", 0.8),
            ],
            A3U_JOINTS,
        ),
    ),
    "mirax2.1": RobotSpec(
        "mirax2.1",
        ASSET / "mirax_description/mirax2.1/mjcf/mirax2.1.xml",
        "base_link",
        "torso_pitch_link",
        MIRAX_JOINTS,
        MIRAX_BODIES,
        MIRAX_GAINS,
        _defaults(
            [
                (r".*_hip_pitch_joint", -0.4),
                (r".*_knee_joint", 0.56),
                (r".*_ankle_pitch_joint", -0.28),
                (r"left_hip_yaw_joint", -0.2),
                (r"right_hip_yaw_joint", 0.2),
                (r"left_shoulder_pitch_joint", 0.2),
                (r"right_shoulder_pitch_joint", 0.2),
                (r"left_shoulder_roll_joint", 0.2),
                (r"right_shoulder_roll_joint", -0.2),
                (r".*_elbow_pitch_joint", -0.8),
            ],
            MIRAX_JOINTS,
        ),
        MIRAX_ALL_BODIES,
    ),
    "g1": RobotSpec(
        "g1",
        ASSET / "unitree_description/mjcf/g1_sim.xml",
        "pelvis",
        "torso_link",
        G1_JOINTS,
        G1_BODIES,
        _g1_pd(),
        _defaults(
            [
                (r".*_hip_pitch_joint", -0.312),
                (r".*_knee_joint", 0.669),
                (r".*_ankle_pitch_joint", -0.363),
                (r".*_elbow_joint", 0.6),
                (r"left_shoulder_roll_joint", 0.2),
                (r"left_shoulder_pitch_joint", 0.2),
                (r"right_shoulder_roll_joint", -0.2),
                (r"right_shoulder_pitch_joint", 0.2),
            ],
            G1_JOINTS,
        ),
    ),
}
ROBOTS["a3"] = ROBOTS["a3u"]
ROBOTS["mirax2_1"] = ROBOTS["mirax2.1"]


def _csv_floats(text: str) -> np.ndarray:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return np.asarray([float(p) for p in parts], dtype=np.float64)


def _csv_names(text: str) -> list[str]:
    return [p.strip() for p in text.split(",") if p.strip()]


def read_onnx_metadata(path: Path) -> dict[str, str]:
    try:
        import onnx
    except ImportError:
        return {}
    model = onnx.load(str(path))
    return {item.key: item.value for item in model.metadata_props}


def apply_onnx_metadata(spec: RobotSpec, meta: dict[str, str]) -> RobotSpec:
    joints = tuple(_csv_names(meta["joint_names"])) if "joint_names" in meta else spec.joints
    bodies = tuple(_csv_names(meta["body_names"])) if "body_names" in meta else spec.bodies
    anchor = meta.get("anchor_body_name", spec.anchor_body)
    named_default = {name: float(spec.default_q[i]) for i, name in enumerate(spec.joints)}
    default_q = np.asarray([named_default.get(name, 0.0) for name in joints], dtype=np.float64)
    if "default_joint_pos" in meta:
        default_q = _csv_floats(meta["default_joint_pos"])
    # PD 和 action_scale 用机器人配置。显式 PD 写进仿真器的刚度是 0，ONNX 导出会把这些关节记成 0。
    if default_q.shape[0] != len(joints):
        raise ValueError(f"default joint pos 长度 {default_q.shape[0]} 与关节数 {len(joints)} 不一致")
    if spec.root_body not in bodies or anchor not in bodies:
        raise ValueError(f"跟踪刚体缺少根 {spec.root_body} 或锚点 {anchor}")
    return RobotSpec(
        spec.name, spec.mjcf, spec.root_body, anchor, joints, bodies, spec.gains, default_q.copy(), spec.all_bodies
    )


class OnnxPolicy:
    def __init__(self, path: Path):
        import onnxruntime as ort

        path = path.expanduser().resolve()
        if path.is_dir():
            decoder = path / "gmt_decoder.onnx"
            single = path / "policy.onnx"
            path = decoder if decoder.is_file() else single
        if not path.is_file():
            raise FileNotFoundError(path)
        opts = ort.SessionOptions()
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.inputs = [item.name for item in self.session.get_inputs()]
        self.encoder = None
        if "obs" not in self.inputs:
            if "proprio_flat" not in self.inputs or "motion_token" not in self.inputs:
                raise ValueError(f"{path.name} 输入是 {self.inputs}，需要 obs，或 proprio_flat + motion_token")
            encoder_path = _find_encoder(path)
            self.encoder = ort.InferenceSession(str(encoder_path), opts, providers=["CPUExecutionProvider"])
        self.path = path

    def act(self, obs: np.ndarray, time_step: int = 0) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)[None]
        if self.encoder is None:
            feed = {"obs": obs}
            if "time_step" in self.inputs:
                feed["time_step"] = np.array([[float(time_step)]], dtype=np.float32)
            outputs = self.session.run(None, feed)
        else:
            names = {item.name: item for item in self.session.get_inputs()}
            proprio_dim = names["proprio_flat"].shape[-1]
            if not isinstance(proprio_dim, int) or proprio_dim <= 0:
                cmd_dim = self.encoder.get_inputs()[0].shape[-1]
                proprio_dim = obs.shape[-1] - int(cmd_dim)
            encoder_input = self.encoder.get_inputs()[0].name
            token = self.encoder.run(None, {encoder_input: obs[:, proprio_dim:]})[0]
            outputs = self.session.run(None, {"proprio_flat": obs[:, :proprio_dim], "motion_token": token})
        return np.asarray(outputs[0], dtype=np.float64).reshape(-1)


def _find_encoder(decoder: Path) -> Path:
    for name in ("gmt_encoder.onnx", "policy_cmd_encoder.onnx"):
        candidate = decoder.with_name(name)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{decoder} 是分段解码器，同目录没有 gmt_encoder.onnx")


def resolve_motions(path: Path) -> list[Path]:
    path = path.expanduser().resolve()
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(item for item in path.rglob("*.npz") if item.is_file())
        if files:
            return files
    raise FileNotFoundError(f"没有找到 npz 动作: {path}")


def _motion_body_indexes(spec: RobotSpec, n_bodies: int, has_names: bool) -> list[int]:
    """没有 body_names 时，整机刚体数组按下标取出跟踪刚体。"""
    if has_names or n_bodies == len(spec.bodies):
        return list(range(len(spec.bodies)))
    catalog = spec.all_bodies
    if catalog is not None and n_bodies == len(catalog):
        lookup = {name: index for index, name in enumerate(catalog)}
        missing = [name for name in spec.bodies if name not in lookup]
        if missing:
            raise ValueError(f"{spec.name} 的整机刚体表缺少 {missing}")
        return [lookup[name] for name in spec.bodies]
    raise ValueError(
        f"动作有 {n_bodies} 个刚体且没有 body_names，无法对齐到 {spec.name} 的 {len(spec.bodies)} 个跟踪刚体"
    )


def load_clip(path: Path, spec: RobotSpec) -> dict[str, np.ndarray | float | int]:
    data = np.load(path)
    try:
        fps = npz_scalar(data["fps"])
        n_bodies = int(np.asarray(data["body_pos_w"]).shape[1])
        body_indexes = _motion_body_indexes(spec, n_bodies, "body_names" in data.files)
        arrays, quat_order = load_motion_arrays(
            data,
            body_indexes,
            list(spec.joints),
            list(spec.bodies),
        )
    finally:
        data.close()
    quat, _ = as_xyzw_quats(arrays["body_quat_w"], quat_order)
    return {
        "fps": fps,
        "joint_pos": np.asarray(arrays["joint_pos"], dtype=np.float64),
        "joint_vel": np.asarray(arrays["joint_vel"], dtype=np.float64),
        "body_pos": np.asarray(arrays["body_pos_w"], dtype=np.float64),
        "body_quat": np.asarray(quat, dtype=np.float64),
        "body_lin_vel": np.asarray(arrays["body_lin_vel_w"], dtype=np.float64),
        "body_ang_vel": np.asarray(arrays["body_ang_vel_w"], dtype=np.float64),
        "num_frames": int(arrays["joint_pos"].shape[0]),
    }


def quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        axis=-1,
    )


def quat_inv_xyzw(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] *= -1.0
    return out


def quat_apply_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[..., :3]
    t = np.cross(xyz, v) * 2.0
    return v + q[..., 3:4] * t + np.cross(xyz, t)


def matrix_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    i, j, k, r = np.moveaxis(q, -1, 0)
    two_s = 2.0 / np.sum(q * q, axis=-1)
    return np.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def ori6_from_quat_xyzw(q: np.ndarray) -> np.ndarray:
    """与训练里 ``matrix_from_quat(...)[..., :2]`` 相同：旋转矩阵前两列，按行展开。"""
    mat = matrix_from_quat_xyzw(q)
    return mat[..., :2].reshape(q.shape[:-1] + (6,))


class Ghost:
    """把参考姿态画成半透明网格，叠在当前仿真场景上。"""

    def __init__(self, model, alpha: float):
        import mujoco

        self.model = model
        self.data = mujoco.MjData(model)
        self.scene = mujoco.MjvScene(model, max(model.ngeom * 2, 1000))
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self.pert = mujoco.MjvPerturb()
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.geom_ids = {
            geom_id
            for geom_id in range(model.ngeom)
            if model.geom_bodyid[geom_id] != 0 and int(model.geom_group[geom_id]) in (0, 1, 2)
        }
        if not self.geom_ids:
            self.geom_ids = {
                geom_id
                for geom_id in range(model.ngeom)
                if model.geom_bodyid[geom_id] != 0 and model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH
            }

    def update(self, qpos: np.ndarray) -> None:
        import mujoco

        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.opt,
            self.pert,
            self.cam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )

    def draw(self, user_scn) -> None:
        import mujoco

        user_scn.ngeom = 0
        for index in range(self.scene.ngeom):
            src = self.scene.geoms[index]
            if src.objtype != mujoco.mjtObj.mjOBJ_GEOM or src.objid not in self.geom_ids:
                continue
            if user_scn.ngeom >= user_scn.maxgeom:
                break
            dst = user_scn.geoms[user_scn.ngeom]
            _copy_geom(dst, src)
            rgba = dst.rgba.copy()
            rgba[:3] = (1.0 - 0.35) * rgba[:3] + 0.35 * GHOST_TINT
            rgba[3] = self.alpha
            dst.rgba[:] = rgba
            dst.category = mujoco.mjtCatBit.mjCAT_DECOR
            dst.transparent = 1
            user_scn.ngeom += 1


def _copy_geom(dst, src) -> None:
    for field in (
        "type",
        "dataid",
        "objtype",
        "objid",
        "category",
        "texcoord",
        "segid",
        "matid",
        "transparent",
        "camdist",
        "modelrbound",
        "emission",
        "specular",
        "shininess",
        "reflectance",
    ):
        if hasattr(src, field) and hasattr(dst, field):
            setattr(dst, field, getattr(src, field))
    dst.pos[:] = src.pos
    dst.mat[:] = src.mat
    dst.size[:] = src.size
    dst.rgba[:] = src.rgba
    dst.label = ""


def _mjcf_with_floor(mjcf: Path) -> Path:
    """没有地面的机器人 MJCF 外包一层平面，避免参考虚影和策略一起掉下去。"""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf))
    if any(int(model.geom_type[i]) == int(mujoco.mjtGeom.mjGEOM_PLANE) for i in range(model.ngeom)):
        return mjcf
    wrapper = Path("/tmp") / f"sim2sim_floor_{mjcf.stem}.xml"
    wrapper.write_text(
        "\n".join(
            [
                '<mujoco model="sim2sim_floor">',
                f'  <include file="{mjcf.resolve()}"/>',
                "  <visual>",
                '    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>',
                "  </visual>",
                "  <worldbody>",
                '    <light pos="0 0 4" dir="0 0 -1" directional="true"/>',
                '    <geom name="sim2sim_floor" type="plane" size="20 20 0.1" rgba="0.28 0.30 0.34 1"',
                '          condim="3" friction="1 0.005 0.0001"/>',
                "  </worldbody>",
                "</mujoco>",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return wrapper


class Sim2Sim:
    def __init__(self, spec: RobotSpec, policy: OnnxPolicy, motions: list[Path], ghost_alpha: float):
        import mujoco

        self.mujoco = mujoco
        self.spec = spec
        self.policy = policy
        self.motions = motions
        self.motion_index = 0
        self.model = mujoco.MjModel.from_xml_path(str(_mjcf_with_floor(spec.mjcf)))
        self.model.opt.timestep = SIM_DT
        self.data = mujoco.MjData(self.model)
        self.ghost = Ghost(self.model, ghost_alpha)
        self.root_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, spec.root_body)
        self.anchor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, spec.anchor_body)
        if self.root_id < 0 or self.anchor_id < 0:
            raise ValueError(f"{spec.mjcf.name} 缺少刚体 {spec.root_body} 或 {spec.anchor_body}")
        self.qpos_adr = []
        self.qvel_adr = []
        self.actuator_ids = []
        effort = []
        for name in spec.joints:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError(f"{spec.mjcf.name} 缺少关节 {name}")
            self.qpos_adr.append(int(self.model.jnt_qposadr[joint_id]))
            self.qvel_adr.append(int(self.model.jnt_dofadr[joint_id]))
            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if actuator_id < 0:
                raise ValueError(f"{spec.mjcf.name} 缺少执行器 {name}")
            self.actuator_ids.append(int(actuator_id))
            if self.model.jnt_actfrclimited[joint_id]:
                low, high = self.model.jnt_actfrcrange[joint_id]
                effort.append(max(abs(float(low)), abs(float(high))))
            else:
                effort.append(np.inf)
        gains = [_match_gain(spec.gains, name) for name in spec.joints]
        self.kp = np.asarray([item.kp for item in gains], dtype=np.float64)
        self.kd = np.asarray([item.kd for item in gains], dtype=np.float64)
        self.effort = np.asarray(effort, dtype=np.float64)
        self.action_scale = np.asarray([item.scale for item in gains], dtype=np.float64)
        self.default_q = spec.default_q.astype(np.float64)
        self.root_index = spec.bodies.index(spec.root_body)
        self.anchor_index = spec.bodies.index(spec.anchor_body)
        self.action = np.zeros(len(spec.joints), dtype=np.float64)
        self.history: deque[np.ndarray] = deque(maxlen=HISTORY_LENGTH)
        self.frame = 0
        self.paused = False
        self.clip = load_clip(motions[0], spec)
        expected = HISTORY_LENGTH * (3 * len(spec.joints) + 6) + CMD_WINDOW * (2 * len(spec.joints) + 6)
        print(
            f"[sim2sim] robot={spec.name} joints={len(spec.joints)} obs={expected} "
            f"policy={policy.path.name} clips={len(motions)}",
            flush=True,
        )

    def _joint_q(self) -> np.ndarray:
        return np.asarray([self.data.qpos[adr] for adr in self.qpos_adr], dtype=np.float64)

    def _joint_dq(self) -> np.ndarray:
        return np.asarray([self.data.qvel[adr] for adr in self.qvel_adr], dtype=np.float64)

    def _body_pose_xyzw(self, body_id: int) -> tuple[np.ndarray, np.ndarray]:
        quat_wxyz = self.data.xquat[body_id]
        quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)
        return self.data.xpos[body_id].copy(), quat_xyzw

    def _set_qpos_from_frame(self, frame: int) -> np.ndarray:
        clip = self.clip
        root_pos = clip["body_pos"][frame, self.root_index]
        root_quat = clip["body_quat"][frame, self.root_index]
        qpos = np.zeros_like(self.data.qpos)
        qpos[:3] = root_pos
        qpos[3:7] = (root_quat[3], root_quat[0], root_quat[1], root_quat[2])
        for adr, value in zip(self.qpos_adr, clip["joint_pos"][frame], strict=True):
            qpos[adr] = value
        return qpos

    def _set_qvel_from_frame(self, frame: int) -> None:
        """与训练复位一致。自由关节角速度是机体系，参考 ``body_ang_vel_w`` 是世界系。"""
        clip = self.clip
        root_quat = clip["body_quat"][frame, self.root_index]
        ang_b = quat_apply_xyzw(quat_inv_xyzw(root_quat), clip["body_ang_vel"][frame, self.root_index])
        self.data.qvel[:] = 0.0
        self.data.qvel[:3] = clip["body_lin_vel"][frame, self.root_index]
        self.data.qvel[3:6] = ang_b
        for adr, value in zip(self.qvel_adr, clip["joint_vel"][frame], strict=True):
            self.data.qvel[adr] = value

    def reset(self, frame: int = 0) -> None:
        self.frame = int(np.clip(frame, 0, self.clip["num_frames"] - 1))
        self.data.qpos[:] = self._set_qpos_from_frame(self.frame)
        self._set_qvel_from_frame(self.frame)
        self.data.ctrl[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        self.action[:] = 0.0
        proprio = self._proprio()
        self.history.clear()
        for _ in range(HISTORY_LENGTH):
            self.history.append(proprio.copy())
        print(
            f"[sim2sim] clip {self.motion_index + 1}/{len(self.motions)} "
            f"{self.motions[self.motion_index].name} frames={self.clip['num_frames']} fps={self.clip['fps']:.1f}",
            flush=True,
        )

    def select_clip(self, delta: int) -> None:
        self.motion_index = (self.motion_index + delta) % len(self.motions)
        self.clip = load_clip(self.motions[self.motion_index], self.spec)
        self.reset(0)

    def _root_ang_vel_b(self) -> np.ndarray:
        """连杆机体系角速度。``mj_objectVelocity(local)`` 在惯量系，和训练的 root link 不一致。"""
        vel_w = np.zeros(6, dtype=np.float64)
        self.mujoco.mj_objectVelocity(
            self.model, self.data, self.mujoco.mjtObj.mjOBJ_BODY, self.root_id, vel_w, 0
        )
        quat = self.data.xquat[self.root_id]
        quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]], dtype=np.float64)
        return quat_apply_xyzw(quat_inv_xyzw(quat_xyzw), vel_w[:3])

    def _proprio(self) -> np.ndarray:
        quat = self.data.xquat[self.root_id]
        quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]], dtype=np.float64)
        gravity = quat_apply_xyzw(quat_inv_xyzw(quat_xyzw), np.array([0.0, 0.0, -1.0]))
        return np.concatenate(
            [self._joint_q(), self._joint_dq() * 0.05, gravity, self._root_ang_vel_b(), self.action]
        )

    def _command(self) -> np.ndarray:
        frames = []
        last = self.clip["num_frames"] - 1
        for offset in range(CMD_WINDOW):
            frames.append(int(np.clip(self.frame + offset, 0, last)))
        joint_pos = self.clip["joint_pos"][frames]
        joint_vel = self.clip["joint_vel"][frames]
        _, robot_quat = self._body_pose_xyzw(self.anchor_id)
        ref_quat = self.clip["body_quat"][frames, self.anchor_index]
        rel_quat = quat_mul_xyzw(quat_inv_xyzw(robot_quat)[None, :], ref_quat)
        return np.concatenate([joint_pos, joint_vel, ori6_from_quat_xyzw(rel_quat)], axis=-1).reshape(-1)

    def _observe(self) -> np.ndarray:
        self.history.append(self._proprio())
        return np.concatenate([np.stack(self.history, axis=0).reshape(-1), self._command()])

    def _apply_pd(self) -> None:
        target = self.default_q + np.clip(self.action, -ACTION_CLIP, ACTION_CLIP) * self.action_scale
        torque = self.kp * (target - self._joint_q()) - self.kd * self._joint_dq()
        torque = np.clip(torque, -self.effort, self.effort)
        self.data.ctrl[self.actuator_ids] = torque

    def step_policy(self) -> None:
        obs = self._observe()
        self.action[:] = self.policy.act(obs, self.frame)
        for _ in range(DECIMATION):
            self._apply_pd()
            self.mujoco.mj_step(self.model, self.data)
        self.frame += 1
        if self.frame >= self.clip["num_frames"]:
            if len(self.motions) > 1:
                self.select_clip(1)
            else:
                self.frame = 0

    def on_key(self, keycode: int) -> None:
        if keycode == 32:
            self.paused = not self.paused
        elif keycode in (ord("r"), ord("R")):
            self.reset(0)
        elif keycode == ord("]"):
            self.select_clip(1)
        elif keycode == ord("["):
            self.select_clip(-1)

    def run(self) -> None:
        import mujoco.viewer

        self.reset(0)
        with mujoco.viewer.launch_passive(self.model, self.data, key_callback=self.on_key) as viewer:
            viewer.cam.distance = 3.0
            viewer.cam.elevation = -15.0
            viewer.cam.azimuth = 140.0
            viewer.cam.lookat[:] = self.data.xpos[self.root_id]
            next_wall = time.perf_counter()
            while viewer.is_running():
                if not self.paused:
                    self.step_policy()
                    next_wall += POLICY_DT
                    delay = next_wall - time.perf_counter()
                    if delay > 0.0:
                        time.sleep(delay)
                    else:
                        next_wall = time.perf_counter()
                qpos = self._set_qpos_from_frame(min(self.frame, self.clip["num_frames"] - 1))
                self.ghost.update(qpos)
                with viewer.lock():
                    self.ghost.draw(viewer.user_scn)
                    viewer.cam.lookat[:2] = self.data.xpos[self.root_id, :2]
                viewer.sync()
                if self.paused:
                    time.sleep(0.02)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MuJoCo sim2sim，并显示参考动作虚影。")
    parser.add_argument("--robot", required=True, choices=sorted(ROBOTS), help="a3u / mirax2.1 / g1")
    parser.add_argument("--onnx", type=Path, required=True, help="policy.onnx，或含 gmt_encoder/gmt_decoder 的目录")
    parser.add_argument("--motion", type=Path, required=True, help="一条 npz，或包含 npz 的目录")
    parser.add_argument("--ghost-alpha", type=float, default=0.45, help="参考虚影不透明度")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = ROBOTS[args.robot]
    meta = {}
    onnx_path = args.onnx.expanduser()
    if onnx_path.is_file():
        meta = read_onnx_metadata(onnx_path)
    elif (onnx_path / "gmt_decoder.onnx").is_file():
        meta = read_onnx_metadata(onnx_path / "gmt_decoder.onnx")
    elif (onnx_path / "policy.onnx").is_file():
        meta = read_onnx_metadata(onnx_path / "policy.onnx")
    if meta:
        spec = apply_onnx_metadata(spec, meta)
    runner = Sim2Sim(spec, OnnxPolicy(args.onnx), resolve_motions(args.motion), args.ghost_alpha)
    runner.run()


if __name__ == "__main__":
    main()
