"""Collective-safe setup for multi-node motion loading (also usable on CPU)."""

from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def initialize_distributed(device):
    """Select CUDA before NCCL initialization or any object collective."""
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)
    if not dist.is_initialized():
        timeout = int(os.environ.get("GMT_DIST_TIMEOUT_SECONDS", "1800"))
        if timeout <= 0:
            raise ValueError("GMT_DIST_TIMEOUT_SECONDS must be positive")
        dist.init_process_group(
            backend="nccl" if str(device).startswith("cuda") else "gloo",
            init_method="env://",
            timeout=timedelta(seconds=timeout),
        )


def coordinates():
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("Initialize the process group before loading a distributed motion pool")
    return 0, 1


def rank_zero_call(function):
    """Broadcast either rank zero's value or its error, never strand workers."""
    rank, world = coordinates()
    payload = [None]
    if rank == 0:
        try:
            payload[0] = (function(), None)
        except Exception as exc:
            payload[0] = (None, f"{type(exc).__name__}: {exc}")
    if world > 1:
        with torch.inference_mode(False):
            dist.broadcast_object_list(payload, src=0)
    result, error = payload[0]
    if error:
        raise RuntimeError(f"Rank 0 setup failed: {error}")
    return result


def all_rank_call(function):
    """All ranks finish loading before continuing, including on local failure."""
    _, world = coordinates()
    result, error = None, None
    try:
        result = function()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [error]
    if world > 1:
        errors = [None] * world
        with torch.inference_mode(False):
            dist.all_gather_object(errors, error)
    if any(errors):
        details = "; ".join(f"rank {rank}: {message}" for rank, message in enumerate(errors) if message)
        raise RuntimeError(f"Distributed setup/load failed: {details}")
    return result


def require_same(value, label):
    _, world = coordinates()
    values = [value]
    if world > 1:
        values = [None] * world
        with torch.inference_mode(False):
            dist.all_gather_object(values, value)
    if any(item != values[0] for item in values):
        raise ValueError(f"Ranks disagree on {label}: {values}")
