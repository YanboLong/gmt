"""Short-interval foot/IMU odometry for querying a lower-rate depth snapshot.

Only joint positions/velocities, IMU orientation, and angular velocity enter the
estimate. Simulator root position and linear velocity are deliberately erased
before FK. Translation is reset at every camera frame, bounding drift to the
camera interval rather than accumulating a privileged global terrain map.

This is a kinematic stance heuristic, not a validated state estimator: slipping,
flight, and feet on different stair levels can violate its stationary-foot
assumption. No contact sensor, terrain truth, or future state is consumed.
"""

import torch

from .geometry import heading, quat_inv, quat_mul, rotate, unit_quat


class DepthOdometry:
    """Estimate base pose in the latest camera capture's heading frame.

    Call ``update`` exactly once per control interval, after reading the camera
    observation so its public frame counter represents the captured image.
    ``state`` uses the existing SuperMimic layout; ``camera_frame`` has shape
    [num_envs], and ``reset`` optionally marks episode boundaries.
    """

    def __init__(self, math, num_envs, dt, *, height_temperature=0.025):
        if num_envs < 1 or dt <= 0 or height_temperature <= 0:
            raise ValueError("Odometry requires positive environment count, timestep, and height temperature")
        self.math, self.dt, self.height_temperature = math, float(dt), float(height_temperature)
        names = math.kinematics.body_names
        self.feet = [names.index(f"{side}_ankle_roll_Link") for side in ("left", "right")]
        self.position = math.default_q.new_zeros((num_envs, 3))
        self.capture_heading = math.default_q.new_zeros((num_envs, 4))
        self.capture_heading[:, 3] = 1
        self.last_frame = torch.full((num_envs,), -1, device=math.default_q.device, dtype=torch.long)
        self.last_velocity = torch.zeros_like(self.position)
        self.stance_weights = math.default_q.new_full((num_envs, 2), 0.5)

    @torch.no_grad()
    def update(self, state, camera_frame, reset=None):
        q, dq, source_root, _ = self.math.layout.unpack(state)
        if len(state) != len(self.position):
            raise ValueError("Odometry state batch differs from its environment count")
        frame = torch.as_tensor(camera_frame, device=state.device, dtype=torch.long).expand_as(self.last_frame)
        fresh = frame != self.last_frame
        if reset is not None:
            fresh = fresh | torch.as_tensor(reset, device=state.device, dtype=torch.bool)
        current_heading = heading(unit_quat(source_root[:, 3:7]))
        self.capture_heading.copy_(torch.where(fresh[:, None], current_heading, self.capture_heading))

        # Build from zeros, not a clone: even NaN simulator xyz / root velocity
        # cannot contaminate the deployable estimate through unused arithmetic.
        root = torch.zeros_like(source_root)
        root[:, 3:7] = unit_quat(source_root[:, 3:7])
        root[:, 10:13] = source_root[:, 10:13]
        # Link-origin velocities avoid a reward-specific COM convention changing
        # the stance estimate. IMU angular velocity includes omega x foot offset.
        bodies = self.math.kinematics(root, q, dq, com_velocity=False)
        feet = bodies[:, self.feet]
        weights = torch.softmax(-feet[:, :, 2] / self.height_temperature, dim=-1)
        velocity_world = -(feet[:, :, 7:10] * weights[..., None]).sum(1)
        velocity_capture = rotate(quat_inv(self.capture_heading), velocity_world)
        self.position.add_(velocity_capture * self.dt)
        self.position.copy_(torch.where(fresh[:, None], 0.0, self.position))
        self.last_velocity.copy_(velocity_capture)
        self.stance_weights.copy_(weights)
        self.last_frame.copy_(frame)
        yaw = unit_quat(quat_mul(quat_inv(self.capture_heading), current_heading))
        return torch.cat((self.position, yaw), -1)
