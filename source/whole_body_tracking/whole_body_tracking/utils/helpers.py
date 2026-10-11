"""Isaac Lab 3.0 config helpers for whole-body tracking scripts."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Sequence

import numpy as np
import torch


def resolve_cfg_entry_point(entry_point):
    """Load a config instance from gym registry entry point (class or module:Class string)."""
    if callable(entry_point):
        mod_path = inspect.getfile(entry_point)
        print(f"[INFO]: Parsing configuration from: {mod_path}")
        return entry_point()

    if isinstance(entry_point, str):
        if entry_point.endswith(".yaml"):
            raise NotImplementedError("YAML entry points are not supported yet.")
        if ":" not in entry_point:
            raise ValueError(f"Invalid entry point: {entry_point}")
        module_name, class_name = entry_point.rsplit(":", 1)
        module = importlib.import_module(module_name)
        cfg_cls = getattr(module, class_name)
        print(f"[INFO]: Parsing configuration from: {entry_point}")
        return cfg_cls() if callable(cfg_cls) else cfg_cls

    return entry_point


def resolve_env_cfg_with_presets(
    task_name: str,
    hydra_args: Sequence[str] | None = None,
    *,
    play_mode: bool = False,
    agent_cfg_entry_point: str | None = "rsl_rl_cfg_entry_point",
):
    """Load env (and optional agent) cfg with Isaac Lab 3.0 ``physics=`` / ``renderer=`` / ``presets=``.

    Args:
        task_name: Gym task id.
        hydra_args: Remaining Hydra override tokens after argparse.
        play_mode: If True, call the env cfg ``play_mode()`` after loading.
        agent_cfg_entry_point: Agent registry key, or None to skip agent cfg.

    Returns:
        ``(env_cfg, agent_cfg)``. ``agent_cfg`` is None when ``agent_cfg_entry_point`` is None.
    """
    from isaaclab_tasks.utils.hydra import resolve_task_config

    env_cfg, agent_cfg = resolve_task_config(
        task_name,
        agent_cfg_entry_point,
        play_mode=play_mode,
        overrides=list(hydra_args or []),
    )
    return env_cfg, agent_cfg


def npz_scalar(value) -> float:
    """Read a scalar stored in npz as 0-d, shape ``(1,)``, or a Python number."""
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"expected a scalar npz field, got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def as_torch(value):
    """Return a torch tensor for Isaac Lab 3.0 ``ProxyArray`` or a plain tensor."""
    torch_attr = getattr(value, "torch", None)
    return torch_attr if torch_attr is not None and not callable(torch_attr) else value


def infer_quat_order(root_quat: np.ndarray) -> str:
    """Infer ``wxyz`` or ``xyzw`` for an upright root quaternion.

    Yaw lives in ``(w, z)``. Comparing ``mean |w|`` with ``mean |z|`` labels a legacy
    wxyz clip as xyzw once the heading turns past 90 degrees. Those frames then spawn
    on their side or upside down. Compare yaw-pair energy instead: wxyz stores it in
    components 0 and 3, xyzw in components 2 and 3.
    """
    q = np.asarray(root_quat, dtype=np.float64)
    wxyz_yaw = np.mean(q[..., 0] ** 2 + q[..., 3] ** 2)
    xyzw_yaw = np.mean(q[..., 2] ** 2 + q[..., 3] ** 2)
    return "xyzw" if xyzw_yaw > wxyz_yaw else "wxyz"


def as_xyzw_quats(quat: np.ndarray | torch.Tensor, quat_order: str | None = None) -> tuple[np.ndarray | torch.Tensor, str]:
    """Return body quaternions in Isaac Lab 3.0 xyzw order.

    Legacy 2.x motion dumps are wxyz (often without a ``quat_order`` field). When the
    order is omitted, :func:`infer_quat_order` is applied to the root body.
    """
    is_torch = isinstance(quat, torch.Tensor)
    np_quat = quat.detach().cpu().numpy() if is_torch else np.asarray(quat)
    if quat_order in ("xyzw", "wxyz"):
        order = quat_order
    else:
        root = np_quat[:, 0] if np_quat.ndim == 3 else np_quat
        order = infer_quat_order(root)
    if order == "wxyz":
        np_quat = np_quat[..., [1, 2, 3, 0]]
        if is_torch:
            quat = torch.as_tensor(np_quat, dtype=quat.dtype, device=quat.device)
        else:
            quat = np_quat
    return quat, order
