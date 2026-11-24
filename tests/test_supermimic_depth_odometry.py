r"""用途：
Depth snapshot motion uses deployable FK/IMU inputs, never simulator odometry.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_odometry.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

from types import SimpleNamespace

import torch
from test_supermimic import fixture
from whole_body_tracking.supermimic.mdp.depth_odometry import DepthOdometry
from whole_body_tracking.supermimic.mdp.geometry import quat_exp, rotate
from whole_body_tracking.supermimic.mdp.state import StateLayout


class TwoFootKinematics:
    """Known FK fixture: each ankle slides on one horizontal coordinate."""

    body_names = ("pelvis_link", "left_ankle_roll_Link", "right_ankle_roll_Link")

    def __call__(self, root, q, dq, *, com_velocity):
        assert com_velocity is False
        bodies = root[:, None].expand(-1, 3, -1).clone()
        local = root.new_zeros((len(root), 2, 3))
        local[..., 0] = q[:, :2]
        local[..., 1] = root.new_tensor([0.1, -0.1])
        local[..., 2] = q[:, 2:4] - 0.8
        offsets = rotate(root[:, None, 3:7], local)
        bodies[:, 1:, :3] += offsets
        local_velocity = torch.zeros_like(local)
        local_velocity[..., 0] = dq[:, :2]
        bodies[:, 1:, 7:10] += rotate(root[:, None, 3:7], local_velocity)
        bodies[:, 1:, 7:10] += torch.cross(root[:, None, 10:13].expand_as(offsets), offsets, dim=-1)
        return bodies


def simple_state(num_envs=2):
    layout = StateLayout()
    math = SimpleNamespace(layout=layout, default_q=torch.zeros(29), kinematics=TwoFootKinematics())
    root = torch.zeros(num_envs, 13)
    root[:, 6] = 1
    state = layout.pack(torch.zeros(num_envs, 29), torch.zeros(num_envs, 29), root, torch.zeros(num_envs, 29))
    return math, state


def test_stationary_feet_imply_opposite_base_motion_and_frames_reset_translation():
    math, state = simple_state()
    _, dq, root, _ = math.layout.unpack(state)
    dq[:, :2] = -0.5
    root[:, 3:7] = quat_exp(torch.tensor([0.0, 0.0, torch.pi / 2]))
    odometry = DepthOdometry(math, 2, 0.02)
    first = odometry.update(state, torch.tensor([1, 1]))
    torch.testing.assert_close(first[:, :3], torch.zeros(2, 3))
    next_pose = odometry.update(state, torch.tensor([1, 1]))
    torch.testing.assert_close(next_pose[:, :3], torch.tensor([[0.01, 0, 0], [0.01, 0, 0]]), atol=1e-6, rtol=0)
    after = odometry.update(state, torch.tensor([2, 1]))
    torch.testing.assert_close(after[:, 0], torch.tensor([0.0, 0.02]))
    reset = odometry.update(state, torch.tensor([2, 1]), reset=torch.tensor([False, True]))
    torch.testing.assert_close(reset[:, 0], torch.tensor([0.01, 0.0]))


def test_yaw_is_imu_change_since_camera_capture():
    math, state = simple_state(1)
    _, _, root, _ = math.layout.unpack(state)
    odometry = DepthOdometry(math, 1, 0.02)
    root[:, 3:7] = quat_exp(torch.tensor([0.0, 0.0, 0.4]))
    odometry.update(state, torch.tensor([7]))
    root[:, 3:7] = quat_exp(torch.tensor([0.0, 0.0, 0.7]))
    pose = odometry.update(state, torch.tensor([7]))
    torch.testing.assert_close(pose[:, 3:7], quat_exp(torch.tensor([[0.0, 0.0, 0.3]])))
    fresh = odometry.update(state, torch.tensor([8]))
    torch.testing.assert_close(fresh[:, 3:7], torch.tensor([[0.0, 0.0, 0.0, 1.0]]), atol=1e-6, rtol=0)


def test_lower_foot_has_more_stance_weight_without_terrain_or_contact_labels():
    math, state = simple_state(1)
    q, dq, _, _ = math.layout.unpack(state)
    q[:, 3] = 0.2  # right foot in swing, 20 cm higher
    dq[:, 0], dq[:, 1] = -0.5, 3.0
    odometry = DepthOdometry(math, 1, 0.02)
    odometry.update(state, torch.tensor([1]))
    pose = odometry.update(state, torch.tensor([1]))
    assert odometry.stance_weights[0, 0] > 0.999
    torch.testing.assert_close(pose[0, 0], torch.tensor(0.01), atol=3e-5, rtol=0)


def test_real_a3_fk_is_invariant_to_privileged_xyz_and_linear_velocity_even_nan():
    math, _, _, seed = fixture(2)
    state = seed["state"].clone()
    q, dq, root, _ = math.layout.unpack(state)
    generator = torch.Generator().manual_seed(81)
    q.copy_(torch.randn(q.shape, generator=generator) * 0.1)
    dq.copy_(torch.randn(dq.shape, generator=generator) * 0.2)
    root[:, 3:7] = quat_exp(torch.tensor([[0.02, 0.01, 0.3], [-0.01, 0.03, -0.6]]))
    root[:, 10:13] = torch.tensor([[0.1, 0.2, 0.3], [-0.2, 0.1, 0.4]])
    changed = state.clone()
    _, _, changed_root, _ = math.layout.unpack(changed)
    changed_root[:, :3] = float("nan")
    changed_root[:, 7:10] = float("nan")
    normal = DepthOdometry(math, 2, 0.02)
    altered = DepthOdometry(math, 2, 0.02)
    for _ in range(4):
        actual = normal.update(state, torch.tensor([1, 1]))
        result = altered.update(changed, torch.tensor([1, 1]))
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, actual, atol=0, rtol=0)
