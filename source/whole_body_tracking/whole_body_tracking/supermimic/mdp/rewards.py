"""Weighted differentiable tracking terms shared by every SuperMimic variant.

Anchors/alignment are supplied by the state protocol. The same kernel is called
from the simulator reward adapter and the imagined policy objective.
"""

import torch

from .geometry import angle_squared


def tracking_reward_terms(cfg, dt, q, action, previous, lower, upper, bodies, reference_bodies,
                          relative_pos, relative_ori, anchor, target):
    b, r = bodies, reference_bodies
    return {
        "motion_body_pos": dt * cfg.motion_body_pos.weight
        * torch.exp(-(relative_pos - b[..., :3]).square().sum(-1).mean(-1) / cfg.motion_body_pos.std**2),
        "motion_body_ori": dt * cfg.motion_body_ori.weight
        * torch.exp(-angle_squared(relative_ori, b[..., 3:7]).mean(-1) / cfg.motion_body_ori.std**2),
        "motion_body_lin_vel": dt * cfg.motion_body_lin_vel.weight
        * torch.exp(-(r[..., 7:10] - b[..., 7:10]).square().sum(-1).mean(-1) / cfg.motion_body_lin_vel.std**2),
        "motion_body_ang_vel": dt * cfg.motion_body_ang_vel.weight
        * torch.exp(-(r[..., 10:13] - b[..., 10:13]).square().sum(-1).mean(-1) / cfg.motion_body_ang_vel.std**2),
        "motion_global_root_pos": dt * cfg.motion_global_root_pos.weight
        * torch.exp(-(target[..., :3] - anchor[..., :3]).square().sum(-1) / cfg.motion_global_root_pos.std**2),
        "motion_global_root_ori": dt * cfg.motion_global_root_ori.weight
        * torch.exp(-angle_squared(target[..., 3:7], anchor[..., 3:7]) / cfg.motion_global_root_ori.std**2),
        "action_rate_l2": dt * cfg.action_rate_l2 * (action - previous).square().sum(-1),
        "joint_limit": dt * cfg.joint_limit * ((q - upper).relu() + (lower - q).relu()).sum(-1),
    }
