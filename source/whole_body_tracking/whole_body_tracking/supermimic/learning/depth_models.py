"""Depth-map refinement and terrain-conditioned SuperMimic networks.

The actor receives ONLY features queried from the camera-derived map. The world
model and critic receive separate features queried from simulator geometry. Map
channels are [height in metres, observed mask], with image rows along local y and
columns along local x. The refiner never marks an unobserved cell as observed.
"""

import torch
from torch import nn

from .models import Critic, MotionPolicy, RunningNorm, WorldModel, mlp, run_mlp


def _extend_linear_inputs(network, extra):
    """Preserve the flat branch, initially ignoring new terrain channels."""
    previous = network[0]
    expanded = nn.Linear(
        previous.in_features + extra,
        previous.out_features,
        device=previous.weight.device,
        dtype=previous.weight.dtype,
    )
    with torch.no_grad():
        expanded.weight.zero_()
        expanded.weight[:, : previous.in_features].copy_(previous.weight)
        expanded.bias.copy_(previous.bias)
    network[0] = expanded


def _extend_norm(previous, extra):
    result = RunningNorm(previous.mean.numel() + extra, eps=previous.eps, max_count=previous.max_count)
    result.to(device=previous.mean.device, dtype=previous.mean.dtype)
    with torch.no_grad():
        result.mean[: previous.mean.numel()].copy_(previous.mean)
        result.var[: previous.var.numel()].copy_(previous.var)
        result.count.copy_(previous.count)
    return result


class DepthMapRefiner(nn.Module):
    """Small online supervised correction of a geometrically projected depth map.

    The bounded residual starts at zero, so an untrained model preserves measured
    geometry. Unknown cells remain zero with a zero validity mask. This network
    does not take privileged terrain labels as an input and does not fill blind
    regions with simulator geometry.
    """

    def __init__(self, width=16, max_residual=0.05):
        super().__init__()
        if width < 1 or max_residual <= 0:
            raise ValueError("Map-refiner width and maximum residual must be positive")
        self.max_residual = float(max_residual)
        self.net = nn.Sequential(
            nn.Conv2d(2, width, 3, padding=1),
            nn.ELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ELU(),
            nn.Conv2d(width, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, projected_map):
        if projected_map.ndim != 4 or projected_map.shape[1] != 2:
            raise ValueError("Depth maps must have shape [batch, 2, local_y, local_x]")
        height = projected_map[:, :1]
        known = torch.nan_to_num(projected_map[:, 1:2], nan=0.0).clamp(0.0, 1.0)
        known = torch.where(torch.isfinite(height), known, 0.0)
        height = torch.where(known > 0, height, 0.0)
        residual = self.max_residual * torch.tanh(self.net(torch.cat((height, known), 1)))
        refined = torch.where(known > 0, height + residual, 0.0)
        return torch.cat((refined, known), 1)


def masked_map_loss(predicted_map, target_height, target_known=None, *, return_weight=False):
    """Mean squared height error over observed, finite, supervised map cells.

    Simulator labels outside the camera's observed region contribute no loss.
    A sample with no observed cells produces finite zero loss and zero gradient.
    ``return_weight`` also exposes the effective supervision weight for pooling
    diagnostics, without changing the optimizer's clamped denominator.
    """
    if target_height.shape != predicted_map[:, 0].shape:
        raise ValueError("Target heights must match [batch, local_y, local_x]")
    valid = (predicted_map[:, 1] > 0) & torch.isfinite(target_height)
    weight = predicted_map[:, 1].detach().clamp(0, 1)
    if target_known is not None:
        if target_known.shape != target_height.shape:
            raise ValueError("Target mask must match the height grid")
        valid = valid & torch.isfinite(target_known) & (target_known > 0)
        weight = weight * torch.nan_to_num(target_known, nan=0.0).clamp(0, 1)
    weight = torch.where(valid, weight, 0.0)
    target = torch.where(valid, target_height, predicted_map[:, 0].detach())
    weight_sum = weight.sum()
    loss = ((predicted_map[:, 0] - target).square() * weight).sum() / weight_sum.clamp_min(1.0)
    return (loss, weight_sum) if return_weight else loss


class TerrainWorldModel(WorldModel):
    """Existing articulated delta dynamics conditioned on privileged terrain.

    ``terrain`` is queried at the current (possibly imagined) root pose on every
    forward call. Its flat channels are [height relative to root, known mask].
    """

    def __init__(self, math, cfg, terrain_dim):
        super().__init__(math, cfg)
        if terrain_dim < 1:
            raise ValueError("Terrain feature dimension must be positive")
        self.terrain_dim = terrain_dim
        _extend_linear_inputs(self.dynamics, terrain_dim)
        self.input_norm = _extend_norm(self.input_norm, terrain_dim)

    def inputs(self, state, action, context, terrain=None):
        # A tuple lets the base integration/observation implementations remain the
        # single source of truth for delta semantics and running normalization.
        if terrain is None:
            context, terrain = context
        return torch.cat((super().inputs(state, action, context), terrain), -1)

    def forward(self, state, action, context, terrain):
        return super().forward(state, action, (context, terrain))

    @torch.no_grad()
    def observe(self, state, action, context, next_state, terrain, valid=None):
        return super().observe(state, action, (context, terrain), next_state, valid=valid)


class TerrainMotionPolicy(MotionPolicy):
    """Motion policy with a separate camera-map feature branch.

    Calling code must query the camera-derived seed map at the predicted pose;
    this network has no reference to the privileged terrain source.
    """

    def __init__(self, math, cfg, terrain_dim):
        super().__init__(math, cfg)
        if terrain_dim < 1:
            raise ValueError("Terrain feature dimension must be positive")
        self.terrain_dim = terrain_dim
        terrain_latent_dim = getattr(cfg, "terrain_latent_dim", 32)
        self.terrain_encoder = mlp(terrain_dim, getattr(cfg, "terrain_hidden", (128, 64)), terrain_latent_dim)
        _extend_linear_inputs(self.decoder, terrain_latent_dim)

    def forward(self, history, goal, terrain):
        motion_latent = self.encode_motion(goal)
        terrain_latent = torch.tanh(run_mlp(self.terrain_encoder, terrain, self.amp))
        inputs = torch.cat((motion_latent, self.obs_norm(history).flatten(-2), terrain_latent), -1)
        return run_mlp(self.decoder, inputs, self.amp)


class TerrainCritic(Critic):
    """Privileged value function; accepts merged features or a separate terrain vector."""

    def __init__(self, math, cfg, terrain_dim):
        super().__init__(math, cfg)
        if terrain_dim < 1:
            raise ValueError("Terrain feature dimension must be positive")
        self.terrain_dim = terrain_dim
        _extend_linear_inputs(self.net, terrain_dim)
        self.norm = _extend_norm(self.norm, terrain_dim)

    def forward(self, features, terrain=None):
        if terrain is not None:
            features = torch.cat((features, terrain), -1)
        return super().forward(features)
