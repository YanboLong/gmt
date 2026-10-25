"""Pure sampling helpers for the isolated GMT SuperMimic task variants."""

from math import isfinite

import torch

DEFAULT_DYNAMICS_RANGES = {
    "mass": (0.9, 1.1),
    "torso_mass": (0.8, 1.3),
    "wrist_payload": (-0.2, 2.0),
    "armature": (0.9, 1.1),
    "wide_armature": (0.8, 1.2),
    "joint_friction": (1.0, 3.0),
}


def uniform_range(shape, bounds, *, device):
    lo, hi = bounds
    if not isfinite(lo) or not isfinite(hi) or lo > hi:
        raise ValueError(f"Invalid randomization range: {bounds}")
    return lo + (hi - lo) * torch.rand(shape, device=device)


def wide_joint(name):
    """The ankle/waist pitch and roll mechanisms use the wider armature range."""
    return name.removeprefix("left_").removeprefix("right_").removesuffix("_joint") in {
        "ankle_pitch",
        "ankle_roll",
        "waist_pitch",
        "waist_roll",
    }


def sample_dynamics(nominal, body_names, joint_names, ranges=None):
    """Sample physical properties; only the explicitly named bodies are modified.

    Mass and inertia share a ratio, preserving each link's radius of gyration.
    Zero armature/friction remain zero and are represented as a neutral ratio.
    """
    ranges = DEFAULT_DYNAMICS_RANGES if ranges is None else ranges
    missing = set(DEFAULT_DYNAMICS_RANGES) - set(ranges)
    if missing:
        raise ValueError(f"Missing dynamics randomization ranges: {sorted(missing)}")
    device = nominal["mass"].device
    n = nominal["mass"].shape[0]
    if nominal["mass"].shape[-1] != len(body_names) or nominal["armature"].shape[-1] != len(joint_names):
        raise ValueError("Dynamics properties must follow their named body/joint ordering")
    if bool((nominal["mass"] <= 0).any()):
        raise ValueError("Randomized moving bodies must have positive nominal mass")
    ratio = uniform_range(nominal["mass"].shape, ranges["mass"], device=device)
    for index, name in enumerate(body_names):
        if name.lower().startswith("torso"):
            ratio[:, index] = uniform_range((n,), ranges["torso_mass"], device=device)
    mass = nominal["mass"] * ratio
    for index, name in enumerate(body_names):
        if "wrist_yaw" in name.lower():
            payload = uniform_range((n,), ranges["wrist_payload"], device=device)
            mass[:, index] = (nominal["mass"][:, index] + payload).clamp_min(0.05)
    ratio = mass / nominal["mass"]
    armature_ratio = uniform_range(nominal["armature"].shape, ranges["armature"], device=device)
    for index, name in enumerate(joint_names):
        if wide_joint(name):
            armature_ratio[:, index] = uniform_range((n,), ranges["wide_armature"], device=device)
    friction_ratio = uniform_range(nominal["friction"].shape, ranges["joint_friction"], device=device)
    if bool((mass <= 0).any() or (armature_ratio <= 0).any() or (friction_ratio <= 0).any()):
        raise ValueError("Mass, armature and friction ratios must be positive")
    return {
        "mass": mass,
        "inertia": nominal["inertia"] * ratio.unsqueeze(-1),
        "armature": nominal["armature"] * armature_ratio,
        "friction": nominal["friction"] * friction_ratio,
        "viscous": nominal["viscous"] * friction_ratio,
    }


def physical_log_ratios(nominal, actual):
    """Encode actual written properties, including viscous-only friction joints."""

    def ratio(value, base):
        active = base.abs() > 1e-8
        safe_base = torch.where(active, base, torch.ones_like(base))
        return torch.where(active, value / safe_base, torch.ones_like(value))

    mass = ratio(actual["mass"], nominal["mass"])
    armature = ratio(actual["armature"], nominal["armature"])
    friction = torch.where(
        nominal["friction"].abs() > 1e-8,
        ratio(actual["friction"], nominal["friction"]),
        ratio(actual["viscous"], nominal["viscous"]),
    )
    values = torch.cat((mass, armature, friction), -1)
    if not bool(torch.isfinite(values).all()) or bool((values <= 0).any()):
        raise ValueError("Actual physical ratios must be finite and positive")
    return values.log()


def push_interval_steps(dt=0.02, interval_s=(3.0, 5.0)):
    lo, hi = interval_s
    if not isfinite(dt) or dt <= 0 or not isfinite(lo) or not isfinite(hi) or lo <= 0 or lo > hi:
        raise ValueError("Push interval and control period must be finite and positive")
    lower, upper = round(lo / dt), round(hi / dt)
    if lower < 1:
        raise ValueError("Push interval must contain at least one control step")
    return lower, upper


def sample_push_countdown(count, device, *, dt=0.02, interval_s=(3.0, 5.0)):
    lower, upper = push_interval_steps(dt, interval_s)
    return torch.randint(lower, upper + 1, (count,), device=device)


def advance_push(countdown, *, velocity=(0.5, 0.5, 0.2, 0.52, 0.52, 0.78), dt=0.02, interval_s=(3.0, 5.0)):
    """Return this step's kick and the next pre-step countdown.

    A stored countdown of one means the kick happens immediately before this
    step's physics. The same helper is used by real and imagined transitions.
    """
    remaining = countdown - 1
    hit = remaining <= 0
    half_width = torch.as_tensor(velocity, dtype=torch.float32, device=countdown.device)
    kick = (2 * torch.rand(*countdown.shape, 6, device=countdown.device) - 1) * half_width
    kick = kick * hit.unsqueeze(-1)
    next_interval = sample_push_countdown(countdown.numel(), countdown.device, dt=dt, interval_s=interval_s)
    return kick, torch.where(hit, next_interval.reshape_as(countdown), remaining)


def apply_velocity_push(state, push, layout):
    """Add a world-frame link-origin velocity kick without changing other state."""
    q, dq, root, previous_action = layout.unpack(state)
    root = torch.cat((root[..., :7], root[..., 7:] + push), -1)
    return layout.pack(q, dq, root, previous_action)
