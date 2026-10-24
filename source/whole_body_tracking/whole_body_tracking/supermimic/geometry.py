"""Differentiable xyzw rotations, with finite derivatives at zero rotation."""

import torch


def unit_quat(q):
    fallback = torch.zeros_like(q)
    fallback[..., 3] = 1
    norm = q.norm(dim=-1, keepdim=True)
    q = torch.where(norm > 1e-8, q / norm.clamp_min(1e-8), fallback)
    return torch.where(q[..., 3:] < 0, -q, q)


def quat_inv(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def quat_mul(a, b):
    a, b = torch.broadcast_tensors(a, b)
    xyz = a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3] + torch.cross(a[..., :3], b[..., :3], dim=-1)
    return torch.cat((xyz, a[..., 3:] * b[..., 3:] - (a[..., :3] * b[..., :3]).sum(-1, keepdim=True)), -1)


def rotate(q, v):
    xyz, v = torch.broadcast_tensors(q[..., :3], v)
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(xyz, t, dim=-1)


def heading(q):
    x, y, z, w = q.unbind(-1)
    angle = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square())) / 2
    zero = torch.zeros_like(angle)
    return torch.stack((zero, zero, angle.sin(), angle.cos()), -1)


def angle_squared(a, b):
    d = unit_quat(quat_mul(a, quat_inv(b)))
    # atan2 rather than acos: finite derivatives at an exact quaternion match.
    angle = 2 * torch.atan2(d[..., :3].norm(dim=-1), d[..., 3].abs().clamp_min(1e-8))
    return angle.square()


def quat_exp(vector):
    angle = vector.norm(dim=-1, keepdim=True)
    return torch.cat((0.5 * torch.sinc(angle / (2 * torch.pi)) * vector, torch.cos(angle / 2)), -1)


def quat_log(q):
    q = unit_quat(q)
    norm = q[..., :3].norm(dim=-1, keepdim=True)
    scale = 2 * torch.atan2(norm, q[..., 3:]) / norm.clamp_min(1e-7)
    scale = torch.where(norm < 1e-7, 2 * torch.ones_like(scale), scale)
    return q[..., :3] * scale


def rotation_6d(q):
    x = q.new_tensor([1.0, 0.0, 0.0]).expand(*q.shape[:-1], 3)
    y = q.new_tensor([0.0, 1.0, 0.0]).expand_as(x)
    return torch.cat((rotate(q, x), rotate(q, y)), -1)
