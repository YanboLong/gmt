"""40-dimensional motion FSQ and optional independent terrain perception token."""

import torch
from torch import nn

from .depth_models import _extend_linear_inputs, _extend_norm
from .models import MotionPolicy, RunningNorm, mlp, run_mlp


class MotionFSQ(nn.Module):
    """The reference FSQ's odd, nine-level case without a codebook dependency.

    Equivalent to vector_quantize_pytorch.FSQ(levels=[9] * 20,
    return_indices=False) applied to two tokens. The 1e-3 bound expansion and
    round straight-through derivative are intentional; plain tanh+round differs.
    Only elementary ONNX operators are needed, and no exponential-size codebook
    or integer code indices are constructed.
    """

    def __init__(self, dimensions=40, tokens=2, levels=9):
        super().__init__()
        if (dimensions, tokens, levels) != (40, 2, 9):
            raise ValueError("Motion FSQ requires 40 dimensions, 2 tokens, and 9 levels")
        self.dimensions, self.tokens, self.levels = dimensions, tokens, levels

    def forward(self, latent):
        bounded = torch.tanh(latent) * 4.004
        quantized = bounded + (torch.round(bounded) - bounded).detach()
        return quantized / 4.0


class GmtMotionPolicy(MotionPolicy):
    def __init__(self, math, cfg):
        super().__init__(math, cfg)
        self.quantizer = MotionFSQ(cfg.latent_dim, cfg.fsq_tokens, cfg.fsq_levels)

    def encode_motion(self, goal):
        return self.quantizer(run_mlp(self.encoder, self.goal_norm(goal), self.amp))

    def forward(self, history, goal):
        latent = self.encode_motion(goal)
        return run_mlp(self.decoder, torch.cat((latent, self.obs_norm(history).flatten(-2)), -1), self.amp)


class GmtTerrainMotionPolicy(GmtMotionPolicy):
    def __init__(self, math, cfg, terrain_dim):
        super().__init__(math, cfg)
        if terrain_dim < 1:
            raise ValueError("Terrain feature dimension must be positive")
        self.terrain_dim = terrain_dim
        self.terrain_encoder = mlp(terrain_dim, cfg.terrain_hidden, cfg.terrain_latent_dim)
        _extend_linear_inputs(self.decoder, cfg.terrain_latent_dim)

    def forward(self, history, goal, terrain):
        motion_latent = self.encode_motion(goal)
        terrain_latent = torch.tanh(run_mlp(self.terrain_encoder, terrain, self.amp))
        inputs = torch.cat((motion_latent, self.obs_norm(history).flatten(-2), terrain_latent), -1)
        return run_mlp(self.decoder, inputs, self.amp)


class GmtCritic(nn.Module):
    def __init__(self, math, cfg):
        super().__init__()
        self.math, self.amp = math, cfg.amp_dtype
        size = (
            math.layout.feature_dim
            + math.layout.action_dim
            + 3 * math.layout.bodies
            + 9
            + math.layout.context_dim
            + cfg.future_frames * math.layout.critic_goal_frame_dim
        )
        self.norm = RunningNorm(size)
        self.net = mlp(size, cfg.critic_hidden, 1)

    def forward(self, features):
        return run_mlp(self.net, self.norm(features), self.amp).squeeze(-1)


class GmtTerrainCritic(GmtCritic):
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
