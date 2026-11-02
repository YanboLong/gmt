"""Normalized compact world model, policy and critic; no independent body predictions."""

from contextlib import contextmanager

import torch
from torch import nn

from ..mdp.geometry import heading, quat_exp, quat_inv, quat_mul, rotate, unit_quat


def mlp(input_dim, hidden, output_dim, *, dynamics=False):
    layers = []
    for width in hidden:
        layers.append(nn.Linear(input_dim, width))
        if dynamics:
            layers.extend((nn.LayerNorm(width), nn.SiLU()))
        else:
            layers.append(nn.ELU())
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    def __init__(self, size, eps=1e-2, max_count=2e8):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.zeros(()))
        self.eps, self.max_count = eps, max_count

    @torch.no_grad()
    def update(self, x, valid=None):
        x = x.detach().reshape(-1, x.shape[-1]).float()
        if not x.numel():
            return
        # Keep the original whole-batch cap semantics without reading a CUDA
        # scalar in Python on every environment step. This also permits a single
        # full graph for collection and world-model normalization updates.
        enabled = self.count < self.max_count
        if valid is None:
            n = x.shape[0]
            mean, var = x.mean(0), x.var(0, unbiased=False)
        else:
            # Fixed-shape reduction keeps finite-state filtering compilable.
            weight = valid.reshape(-1, 1).to(x.dtype)
            n = weight.sum()
            safe_x = torch.where(weight.bool(), x, torch.zeros_like(x))
            mean = safe_x.sum(0) / n.clamp_min(1)
            var = ((safe_x - mean).square() * weight).sum(0) / n.clamp_min(1)
            enabled = enabled & (n > 0)
        total = self.count + n
        if valid is not None:
            total = total.clamp_min(1)
        delta = mean - self.mean
        merged = (self.var * self.count + var * n + delta.square() * self.count * n / total) / total
        self.mean.copy_(torch.where(enabled, self.mean + delta * n / total, self.mean))
        self.var.copy_(torch.where(enabled, merged.clamp_min(0), self.var))
        self.count.copy_(torch.where(enabled, total, self.count))

    def std(self):
        return (self.var + self.eps**2).sqrt()

    def forward(self, x):
        return (x - self.mean) / self.std()


def run_mlp(net, value, amp):
    if amp == "bf16" and value.is_cuda:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return net(value).float()
    return net(value)


@contextmanager
def frozen(*modules):
    parameters = list(dict.fromkeys(p for module in modules for p in module.parameters()))
    flags = [p.requires_grad for p in parameters]
    try:
        for p in parameters:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(parameters, flags, strict=True):
            p.requires_grad_(flag)


class WorldModel(nn.Module):
    def __init__(self, math, cfg):
        super().__init__()
        self.math, self.amp = math, cfg.amp_dtype
        self.explicit_integration = cfg.explicit_integration
        layout = math.layout
        size = layout.feature_dim + layout.action_dim + layout.context_dim
        self.dynamics = mlp(size, cfg.world_hidden, layout.delta_dim, dynamics=True)
        self.input_norm = RunningNorm(size)
        self.output_norm = RunningNorm(layout.delta_dim, eps=1e-4)
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)

    def inputs(self, state, action, context):
        return torch.cat((self.math.features(state), action, self.math.normalize_context(context)), -1)

    @torch.no_grad()
    def observe(self, state, action, context, next_state, valid=None):
        self.input_norm.update(self.inputs(state, action, context), valid)
        self.output_norm.update(self.target_delta(state, next_state), valid)

    def target_delta(self, state, next_state):
        """Direct increments in revision 4; the optional branch reads legacy model semantics."""
        delta = self.math.delta(state, next_state)
        if not self.explicit_integration:
            return delta
        _, _, root, _ = self.math.layout.unpack(state)
        _, next_dq, next_root, _ = self.math.layout.unpack(next_state)
        dp, dr, dv, dw, jq, jv = delta.split((3, 3, 3, 3, self.math.layout.joints, self.math.layout.joints), -1)
        dt = self.math.dt
        dp = dp - dt * rotate(quat_inv(heading(root[..., 3:7])), next_root[..., 7:10])
        dr = dr - dt * rotate(quat_inv(unit_quat(root[..., 3:7])), next_root[..., 10:13])
        return torch.cat((dp, dr, dv, dw, jq - dt * next_dq, jv), -1)

    def forward(self, state, action, context):
        q, dq, root, _ = self.math.layout.unpack(state)
        value = run_mlp(self.dynamics, self.input_norm(self.inputs(state, action, context)), self.amp)
        delta = value * self.output_norm.std() + self.output_norm.mean
        dp, dr, dv, dw, jq, jv = delta.split((3, 3, 3, 3, self.math.layout.joints, self.math.layout.joints), -1)
        quat = unit_quat(root[..., 3:7])
        v_next = root[..., 7:10] + rotate(quat, dv)
        w_next = root[..., 10:13] + rotate(quat, dw)
        dq_next = dq + jv
        dt = self.math.dt if self.explicit_integration else 0.0
        dest = torch.cat(
            (
                root[..., :3] + dt * v_next + rotate(heading(quat), dp),
                unit_quat(quat_mul(quat, quat_exp(dr + dt * rotate(quat_inv(quat), w_next)))),
                v_next,
                w_next,
            ),
            -1,
        )
        return self.math.layout.pack(q + dt * dq_next + jq, dq_next, dest, action)


class MotionPolicy(nn.Module):
    def __init__(self, math, cfg):
        super().__init__()
        self.math, self.amp = math, cfg.amp_dtype
        goal_dim = cfg.future_frames * math.layout.goal_frame_dim
        self.encoder = mlp(goal_dim, cfg.encoder_hidden, cfg.latent_dim)
        self.decoder = mlp(
            cfg.latent_dim + cfg.history_length * math.layout.observation_dim, cfg.decoder_hidden, math.layout.action_dim
        )
        self.obs_norm = RunningNorm(math.layout.observation_dim)
        self.goal_norm = RunningNorm(goal_dim)
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.01)
        nn.init.zeros_(self.decoder[-1].bias)

    def encode_motion(self, goal):
        return torch.tanh(run_mlp(self.encoder, self.goal_norm(goal), self.amp))

    def forward(self, history, goal):
        latent = self.encode_motion(goal)
        return run_mlp(self.decoder, torch.cat((latent, self.obs_norm(history).flatten(-2)), -1), self.amp)


class Critic(nn.Module):
    def __init__(self, math, cfg):
        super().__init__()
        self.math, self.amp = math, cfg.amp_dtype
        size = (
            math.layout.feature_dim
            + math.layout.joints
            + 3 * math.layout.bodies
            + 9
            + math.layout.context_dim
            + cfg.future_frames * math.layout.goal_frame_dim
        )
        self.norm = RunningNorm(size)
        self.net = mlp(size, cfg.critic_hidden, 1)

    def forward(self, features):
        return run_mlp(self.net, self.norm(features), self.amp).squeeze(-1)
