"""Read future reference windows without copying the motion library into replay."""

import numpy as np
import torch

from .kinematics import A3UKinematics


def motion_velocity_modes(files, override="auto"):
    """Resolve each NPZ's velocity convention without modifying shared GMT loaders.

    A3U retarget v2 stores link-position finite differences. Legacy Isaac Lab
    exports store body COM velocities. An explicit override handles other producers.
    """
    if override not in {"auto", "link", "com"}:
        raise ValueError("reference_velocity must be auto, link or com")
    if override != "auto":
        return [override] * len(files)
    modes = []
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            if "body_velocity_reference" in data:
                mode = str(data["body_velocity_reference"].item())
                if mode not in {"link", "com"}:
                    raise ValueError(f"Unsupported body_velocity_reference in {file}: {mode}")
            elif (
                "retarget_version" in data
                and str(data["retarget_version"].item()) == "2"
                and "target_robot" in data
                and str(data["target_robot"].item()).startswith("a3_ultra")
            ):
                mode = "link"
            else:
                mode = "com"
            modes.append(mode)
    return modes


class ReferenceBank:
    def __init__(self, tensors, offsets, lengths, layout, kinematics=None, velocity_modes=None):
        self.tensors, self.offsets, self.lengths, self.layout = tensors, offsets, lengths, layout
        self.kinematics = (kinematics or A3UKinematics()).to(tensors["joint_pos"].device)
        self.velocity_modes = list(velocity_modes) if velocity_modes is not None else ["com"] * len(lengths)
        if len(self.velocity_modes) != len(lengths) or any(mode not in {"link", "com"} for mode in self.velocity_modes):
            raise ValueError("Velocity modes must specify link/com for each motion")
        self.root_is_com = torch.tensor([mode == "com" for mode in self.velocity_modes], device=lengths.device)

    def frames(self, motion, frame, count):
        times = frame[..., None] + torch.arange(count, device=frame.device)
        valid = (times >= 0) & (times < self.lengths[motion, None])
        times = torch.minimum(times.clamp_min(0), self.lengths[motion, None] - 1)
        indices = self.offsets[motion, None] + times
        q, dq = (self.tensors[key][indices] for key in ("joint_pos", "joint_vel"))
        root = torch.cat(
            tuple(
                self.tensors[key][indices, 0]
                for key in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
            ),
            -1,
        )
        root = torch.where(self.root_is_com[motion][..., None, None], self.kinematics.root_from_com(root), root)
        state = self.layout.pack(q, dq, root, torch.zeros_like(q[..., : self.layout.action_dim]))
        return state, valid
