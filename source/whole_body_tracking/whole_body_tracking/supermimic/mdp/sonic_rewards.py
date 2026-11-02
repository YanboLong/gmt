"""Differentiable GMT-Sonic VR and SONIC 035 motor/anti-shake rewards.

Adapted from sonic_for_a3's rewards.py and a3_motor_model.py (Apache-2.0;
see assets/a3_motor_model/LICENSE). No IsaacLab or external repository imports.
Motor requests are reconstructed at the control-step endpoint, before effort
clipping, using the same PD parameters and calibration in both reward paths.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .geometry import quat_inv, rotate
from ..task_config.mdp import SonicRewardsCfg, restore_reward_configuration  # compatibility export

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "a3_motor_model"
REWARD_WEIGHTS = SonicRewardsCfg().weights()  # Historical public constant; task instances own their weights.

PARALLEL_PAIRS = (
    ("left_ankle", "left_ankle_pitch_joint", "left_ankle_roll_joint"),
    ("right_ankle", "right_ankle_pitch_joint", "right_ankle_roll_joint"),
    ("waist", "waist_pitch_joint", "waist_roll_joint"),
)


def motor_family(name):
    if "_knee_joint" in name:
        return "PFP110"
    if "_hip_" in name or name == "waist_yaw_joint":
        return "PFP93"
    if "_shoulder_pitch_joint" in name or "_shoulder_roll_joint" in name:
        return "PFP78"
    if any(part in name for part in ("_shoulder_yaw_joint", "_elbow_joint", "_wrist_roll_joint")):
        return "PFP59"
    if "_wrist_pitch_joint" in name or "_wrist_yaw_joint" in name:
        return "PFP41"
    return None


def torque_limit(speed, curve):
    """Conservative reward_024 curve: plateau, then linear decline to zero."""
    knee, end, peak = curve.unbind(-1)
    return peak * (1 - ((speed.abs() - knee) / (end - knee)).clamp(0, 1))


def motor_penalty(torque, speed, curve, cfg=None):
    cfg = SonicRewardsCfg() if cfg is None else cfg
    limit = torque_limit(speed, curve)
    utilization = (torque.abs() / limit.clamp_min(torch.finfo(torch.float32).eps)).clamp(0, cfg.utilization_cap)
    return (cfg.lambda_soft * utilization.clamp_max(1).pow(cfg.soft_exponent)
            + cfg.lambda_violation * (utilization - 1).relu().pow(cfg.violation_exponent)).sum(-1)


class ParallelJacobian(nn.Module):
    def __init__(self, name, device):
        super().__init__()
        with np.load(ASSET_DIR / f"{name}_jacobi.npz", allow_pickle=False) as data:
            for key in ("pitch_axis", "roll_axis", "J"):
                value = torch.as_tensor(data[key].copy(), dtype=torch.float32, device=device)
                if not torch.isfinite(value).all():
                    raise ValueError(f"Nonfinite {name} Jacobian table: {key}")
                self.register_buffer(key, value, persistent=False)
        if self.J.shape != (len(self.pitch_axis), len(self.roll_axis), 2, 2):
            raise ValueError(f"Invalid {name} Jacobian table shape")
        for axis in (self.pitch_axis, self.roll_axis):
            if len(axis) < 2 or not torch.all(axis[1:] > axis[:-1]):
                raise ValueError(f"Invalid {name} Jacobian coordinate axis")

    def forward(self, position):
        # Preserve upstream bilinear interpolation, including boundary clamping.
        # searchsorted chooses cells; weights remain differentiable in q.
        pitch, roll = position.unbind(-1)
        ph = torch.searchsorted(self.pitch_axis, pitch.contiguous()).clamp(1, len(self.pitch_axis) - 1)
        rh = torch.searchsorted(self.roll_axis, roll.contiguous()).clamp(1, len(self.roll_axis) - 1)
        pl, rl = ph - 1, rh - 1
        pw = ((pitch - self.pitch_axis[pl]) / (self.pitch_axis[ph] - self.pitch_axis[pl])).clamp(0, 1)
        rw = ((roll - self.roll_axis[rl]) / (self.roll_axis[rh] - self.roll_axis[rl])).clamp(0, 1)
        pw, rw = pw[..., None, None], rw[..., None, None]
        low = self.J[pl, rl] * (1 - rw) + self.J[pl, rh] * rw
        high = self.J[ph, rl] * (1 - rw) + self.J[ph, rh] * rw
        return low * (1 - pw) + high * pw


def parallel_motor_state(jacobian, velocity, torque):
    a, b = jacobian[..., 0, 0], jacobian[..., 0, 1]
    c, d = jacobian[..., 1, 0], jacobian[..., 1, 1]
    det = a * d - b * c
    # The supplied tables are far from singular. Guard extrapolated/model states
    # without changing the mapping within their calibrated range.
    det = torch.where(det.abs() < 1e-6, torch.where(det < 0, -1e-6, 1e-6), det)
    v0, v1 = velocity.unbind(-1)
    motor_velocity = torch.stack(((d * v0 - b * v1) / det, (a * v1 - c * v0) / det), -1)
    motor_torque = (jacobian * torque[..., :, None]).sum(-2)
    return motor_velocity, motor_torque


class SonicRewards(nn.Module):
    """Only the four requested terms; buffers never enlarge actor checkpoints."""

    def __init__(self, joint_names, body_names, default_q, kp, kd, action_scale, *, cfg=None):
        super().__init__()
        if len(joint_names) != 29 or len(set(joint_names)) != 29:
            raise ValueError("SONIC rewards require the 29 named active A3 joints")
        self.cfg = SonicRewardsCfg() if cfg is None else cfg
        if self.cfg.vr_revision not in (1, 2):
            raise ValueError("Unsupported SuperMimic VR reward revision")
        self.joint_names = tuple(joint_names)
        device = default_q.device
        for name, value in (("default_q", default_q), ("kp", kp), ("kd", kd), ("action_scale", action_scale)):
            value = torch.as_tensor(value, device=device, dtype=torch.float32).detach().clone()
            if value.shape != (29,) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid SONIC reward {name}; expected 29 finite values")
            if name in ("kp", "kd", "action_scale") and torch.any(value < 0):
                raise ValueError(f"Negative SONIC reward {name}")
            self.register_buffer(name, value, persistent=False)
        self.pelvis_index = body_names.index("pelvis_link")
        anti_shake_names = ("torso_Link", "left_wrist_yaw_Link", "right_wrist_yaw_Link")
        self.anchor_name = "torso_Link" if self.cfg.vr_revision == 2 else "pelvis_link"
        self.anchor_index = body_names.index(self.anchor_name)
        self.point_names = (
            ("left_wrist_yaw_Link", "right_wrist_yaw_Link", "left_ankle_roll_Link", "right_ankle_roll_Link")
            if self.cfg.vr_revision == 2 else anti_shake_names
        )
        self.register_buffer(
            "point_indices", torch.tensor([body_names.index(n) for n in self.point_names], device=device), persistent=False
        )
        # VR follows wrists/feet; anti-shake still follows the original torso/wrists.
        self.register_buffer(
            "anti_shake_indices", torch.tensor([body_names.index(n) for n in anti_shake_names], device=device),
            persistent=False,
        )
        self.register_buffer(
            "point_offsets",
            (self.default_q.new_zeros(4, 3) if self.cfg.vr_revision == 2 else
             self.default_q.new_tensor([[0.0507937, 0.00056856, 0.55502408], [0, 0, 0], [0, 0, 0]])),
            persistent=False,
        )
        with (ASSET_DIR / "reward_024_tn_curves.csv").open() as stream:
            columns = ("plateau_end_rad_s", "zero_torque_speed_rad_s", "plateau_torque_nm")
            curves = {row["motor_family"]: [float(row[k]) for k in columns] for row in csv.DictReader(stream)}
        serial = [i for i, name in enumerate(joint_names) if motor_family(name) is not None]
        pairs = [[joint_names.index(pitch), joint_names.index(roll)] for _, pitch, roll in PARALLEL_PAIRS]
        if sorted(serial + [i for pair in pairs for i in pair]) != list(range(29)):
            raise ValueError("Serial and parallel motor mapping must cover all active joints exactly once")
        self.register_buffer("serial_indices", torch.tensor(serial, device=device), persistent=False)
        self.register_buffer(
            "serial_curves",
            self.default_q.new_tensor([curves[motor_family(joint_names[i])] for i in serial]),
            persistent=False,
        )
        self.register_buffer("parallel_indices", torch.tensor(pairs, device=device), persistent=False)
        self.register_buffer("parallel_curve", self.default_q.new_tensor(curves["PFP78"]), persistent=False)
        self.tables = nn.ModuleList([ParallelJacobian(name, device) for name, _, _ in PARALLEL_PAIRS])
        filenames = [f"{name}_jacobi.npz" for name, _, _ in PARALLEL_PAIRS] + ["reward_024_tn_curves.csv"]
        self.asset_hashes = {name: hashlib.sha256((ASSET_DIR / name).read_bytes()).hexdigest() for name in filenames}

    def contract(self):
        result = dict(
            revision=self.cfg.vr_revision,
            source="gmt-sonic + sonic_for_a3/035" if self.cfg.vr_revision == 2 else "sonic_for_a3/035",
            weights=self.cfg.weights(),
            local_anchor=self.anchor_name,
            local_std=self.cfg.tracking_vr_5point_local.std,
            anti_shake_threshold=self.cfg.anti_shake_threshold,
            point_bodies=list(self.point_names),
            point_offsets=self.point_offsets.tolist(),
            joint_names=list(self.joint_names),
            pd={name: getattr(self, name).tolist() for name in ("default_q", "kp", "kd", "action_scale")},
            motor_request="unclipped PD at control-step endpoint; calibrated target; no feedforward",
            tn_profile="reward_024",
            lambda_soft=self.cfg.lambda_soft,
            lambda_violation=self.cfg.lambda_violation,
            soft_exponent=self.cfg.soft_exponent,
            violation_exponent=self.cfg.violation_exponent,
            utilization_cap=self.cfg.utilization_cap,
            assets=dict(self.asset_hashes),
        )
        if self.cfg.vr_revision == 2:
            result.update(
                tracking_vr_source="Tracking-Flat-A3U-Sonic-v0",
                anti_shake_bodies=["torso_Link", "left_wrist_yaw_Link", "right_wrist_yaw_Link"],
            )
        return result

    def requested_torque(self, q, dq, action, calibration):
        target = self.default_q + calibration + self.action_scale * action.float()
        return self.kp * (target - q[..., :29].float()) - self.kd * dq[..., :29].float()

    def motor_terms(self, q, dq, torque):
        q, dq, torque = q.float(), dq.float(), torque.float()
        serial = motor_penalty(torque[..., self.serial_indices], dq[..., self.serial_indices], self.serial_curves, self.cfg)
        parallel = torch.zeros_like(serial)
        for i, table in enumerate(self.tables):
            ids = self.parallel_indices[i]
            jacobian = table(q[..., ids])
            velocity, effort = parallel_motor_state(jacobian, dq[..., ids], torque[..., ids])
            parallel = parallel + motor_penalty(effort, velocity, self.parallel_curve, self.cfg)
        return serial, parallel

    def local_points(self, bodies):
        points = bodies[..., self.point_indices, :3] + rotate(
            bodies[..., self.point_indices, 3:7], self.point_offsets)
        anchor = bodies[..., self.anchor_index, :]
        return rotate(quat_inv(anchor[..., None, 3:7]), points - anchor[..., None, :3])

    def forward(self, q, dq, action, bodies, reference_bodies, calibration):
        error = (self.local_points(bodies) - self.local_points(reference_bodies)).square().sum(-1).mean(-1)
        speed = bodies[..., self.anti_shake_indices, 10:13].norm(dim=-1)
        torque = self.requested_torque(q, dq, action, calibration)
        serial, parallel = self.motor_terms(q, dq, torque)
        return {
            "tracking_vr_5point_local": self.cfg.tracking_vr_5point_local.weight * torch.exp(-error / self.cfg.tracking_vr_5point_local.std**2),
            "anti_shake_ang_vel": self.cfg.anti_shake_ang_vel * (speed - self.cfg.anti_shake_threshold).relu().square().mean(-1),
            "motor_tn_serial": self.cfg.motor_tn_serial * serial,
            "motor_tn_parallel": self.cfg.motor_tn_parallel * parallel,
        }
