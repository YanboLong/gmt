# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

#  Copyright (c) 2020 Preferred Networks, Inc.

from __future__ import annotations

import torch
from torch import nn
import whole_body_tracking.rsl_rl.utils.mp_util as mp_util
import numpy as np

class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, eps=1e-2, until=None):
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
            exceeds it.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.update_enabled = True
        self.defer_updates = False
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_pending_count", torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer("_pending_sum", torch.zeros_like(self._mean, dtype=torch.float64), persistent=False)
        self.register_buffer("_pending_square_sum", torch.zeros_like(self._mean, dtype=torch.float64), persistent=False)

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    def forward(self, x):
        """Normalize mean and variance of values based on empirical values.

        Args:
            x (ndarray or Variable): Input values

        Returns:
            ndarray or Variable: Normalized output values
        """

        if self.training:
            self.update(x)
        return self.normalize(x)

    def normalize(self, x):
        """Transform a reset/bootstrap observation without counting it again."""
        return (x - self._mean) / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x):
        """Learn input values without computing the output values of them"""

        if not self.update_enabled or (self.until is not None and self.count >= self.until):
            return

        if self.defer_updates:
            # Keep the transform fixed throughout a rollout and PPO update.
            # Merge only NEW samples across ranks, never their shared history.
            variance, mean = torch.var_mean(x, dim=0, unbiased=False, keepdim=True)
            self._pending_count.add_(x.shape[0])
            self._pending_sum.add_(mean.double() * x.shape[0])
            self._pending_square_sum.add_((variance.double() + mean.double().square()) * x.shape[0])
            return

        count_x = x.shape[0]
        self.count += count_x
        rate = count_x / self.count

        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        # Preserve the normal buffer: rollout updates run in inference_mode,
        # but checkpoint/rollback loading copies into it outside that context.
        self._std.copy_(torch.sqrt(self._var))

    @torch.no_grad()
    def synchronize(self):
        """Called by ALL ranks after a successful PPO update (outside inference mode)."""
        moments = torch.cat((self._pending_count.reshape(1), self._pending_sum.flatten(),
                             self._pending_square_sum.flatten()))
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(moments)
        count = moments[0]
        if count > 0:
            size = self._mean.numel()
            mean = moments[1:1 + size].view_as(self._mean) / count
            variance = (moments[1 + size:].view_as(self._var) / count - mean.square()).clamp_min(0)
            total = self.count.double() + count
            rate = count / total
            delta = mean - self._mean.double()
            self._var.copy_((self._var.double() * (1 - rate) + variance * rate
                             + delta.square() * rate * (1 - rate)).clamp_min(0))
            self._mean.add_((rate * delta).to(self._mean.dtype))
            self._std.copy_(self._var.sqrt())
            self.count.copy_(total.long())
        self.clear_pending()

    def clear_pending(self):
        self._pending_count.zero_()
        self._pending_sum.zero_()
        self._pending_square_sum.zero_()

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        result = super().load_state_dict(state_dict, strict=strict, **kwargs)
        self.clear_pending()
        return result

    @torch.jit.unused
    def inverse(self, y):
        return y * (self._std + self.eps) + self._mean


class EmpiricalDiscountedVariationNormalization(nn.Module):
    """Reward normalization from Pathak's large scale study on PPO.

    Reward normalization. Since the reward function is non-stationary, it is useful to normalize
    the scale of the rewards so that the value function can learn quickly. We did this by dividing
    the rewards by a running estimate of the standard deviation of the sum of discounted rewards.
    """

    def __init__(self, shape, eps=1e-2, gamma=0.99, until=None):
        super().__init__()

        self.emp_norm = EmpiricalNormalization(shape, eps, until)
        self.disc_avg = DiscountedAverage(gamma)

    def forward(self, rew):
        if self.training:
            # update discounected rewards
            avg = self.disc_avg.update(rew)

            # update moments from discounted rewards
            self.emp_norm.update(avg)

        if self.emp_norm._std > 0:
            return rew / self.emp_norm._std
        else:
            return rew


class DiscountedAverage:
    r"""Discounted average of rewards.

    The discounted average is defined as:

    .. math::

        \bar{R}_t = \gamma \bar{R}_{t-1} + r_t

    Args:
        gamma (float): Discount factor.
    """

    def __init__(self, gamma):
        self.avg = None
        self.gamma = gamma

    def update(self, rew: torch.Tensor) -> torch.Tensor:
        if self.avg is None:
            self.avg = rew
        else:
            self.avg = self.avg * self.gamma + rew
        return self.avg

class Normalizer(torch.nn.Module):
    def __init__(self, shape, device, init_mean=None, init_std=None, min_std=1e-4, clip=np.inf, dtype=torch.float):
        super().__init__()
        
        self._min_var = min_std * min_std
        self._clip = clip
        self.dtype = dtype
        self._build_params(shape, device, init_mean, init_std)
        return

    def record(self, x):
        shape = self.get_shape()
        assert len(x.shape) > len(shape)

        x = x.flatten(start_dim=0, end_dim=len(x.shape) - len(shape) - 1)

        self._new_count += x.shape[0]
        self._new_sum += torch.sum(x, axis=0)
        self._new_sum_sq += torch.sum(torch.square(x), axis=0)
        return

    def update(self):
        if (self._mean_sq is None):
            self._mean_sq = self._calc_mean_sq(self._mean, self._std)
            
        self._new_count = mp_util.reduce_sum(self._new_count)
        mp_util.reduce_inplace_sum(self._new_sum)
        mp_util.reduce_inplace_sum(self._new_sum_sq)
        
        new_count = self._new_count
        new_mean = self._new_sum / new_count
        new_mean_sq = self._new_sum_sq / new_count
        
        new_total = self._count + new_count
        w_old = self._count.type(torch.float) / new_total.type(torch.float)
        w_new = float(new_count) / new_total.type(torch.float)

        self._mean[:] = w_old * self._mean + w_new * new_mean
        self._mean_sq[:] = w_old * self._mean_sq + w_new * new_mean_sq
        self._count[:] = new_total

        self._std[:] = self._calc_std(self._mean, self._mean_sq)

        self._new_count = 0
        self._new_sum[:] = 0
        self._new_sum_sq[:] = 0
        return

    def get_shape(self):
        return self._mean.shape

    def get_count(self):
        return self._count

    def get_mean(self):
        return self._mean

    def get_std(self):
        return self._std

    def set_mean_std(self, mean, std):
        shape = self.get_shape()
        
        assert mean.shape == shape and std.shape == shape, \
            print("Normalizer shape mismatch, expecting size {:d}, but got {:d} and {:d}".format(shape, mean.shape, std.shape))
        
        self._mean[:] = mean
        self._std[:] = std
        self._mean_sq[:] = self._calc_mean_sq(self._mean, self._std)
        return

    def normalize(self, x):
        norm_x = (x - self._mean) / self._std
        norm_x = torch.clamp(norm_x, -self._clip, self._clip)
        return norm_x.type(self.dtype)

    def unnormalize(self, norm_x):
        x = norm_x * self._std + self._mean
        return x.type(self.dtype)
    
    def _calc_std(self, mean, mean_sq):
        var = mean_sq - torch.square(mean)
        var = torch.clamp_min(var, self._min_var)
        std = torch.sqrt(var)
        std = std.type(self.dtype)
        return std

    def _calc_mean_sq(self, mean, std):
        mean_sq = torch.square(std) + torch.square(mean)
        mean_sq = mean_sq.type(self.dtype)
        return mean_sq

    def _build_params(self, shape, device, init_mean, init_std):
        self._count = torch.nn.Parameter(torch.zeros([1], device=device, requires_grad=False, dtype=torch.long), requires_grad=False)
        self._mean = torch.nn.Parameter(torch.zeros(shape, device=device, requires_grad=False, dtype=self.dtype), requires_grad=False)
        self._std = torch.nn.Parameter(torch.ones(shape, device=device, requires_grad=False, dtype=self.dtype), requires_grad=False)

        if init_mean is not None:
            assert init_mean.shape == shape, \
            print('Normalizer init mean shape mismatch, expecting {:d}, but got {:d}'.shape(shape, init_mean.shape))
            self._mean[:] = init_mean

        if init_std is not None:
            assert init_std.shape == shape, \
            print('Normalizer init std shape mismatch, expecting {:d}, but got {:d}'.format(shape, init_std.shape))
            self._std[:] = init_std

        self._mean_sq = None
        
        self._new_count = 0
        self._new_sum = torch.zeros_like(self._mean)
        self._new_sum_sq = torch.zeros_like(self._mean)
        return
