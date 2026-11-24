r"""用途：
Independent checks for consumers of the consolidated A3U asset family.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_a3u_asset_consumers.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import importlib.util
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from whole_body_tracking.assets import A3U_PASSIVE_USD, A3U_RIGID_MJCF


ROOT = Path(__file__).resolve().parents[1]


def audit_module():
    spec = importlib.util.spec_from_file_location("a3u_consumer_audit", ROOT / "tools/audit_motion_data.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_audit_clearance_and_com_match_native_mujoco():
    """Exercise mesh, sphere, box and cylinder bounds with articulated poses."""
    audit = audit_module()
    geometry = audit.Geometry()
    model = mujoco.MjModel.from_xml_path(str(A3U_RIGID_MJCF))
    data = mujoco.MjData(model)
    names = sorted(geometry.controlled_joints)
    assert len(names) == 29
    q = np.random.default_rng(713).uniform(-.2, .2, (3, len(names)))
    q[0] = 0
    root_pos = np.array([[.2, -.1, 1.1]] * len(q))
    root_rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    clearance, _, com, _, _ = geometry.measure(q, names, root_pos, root_rot, audit.Criteria())
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    assert len(free) == 1
    root_adr = int(model.jnt_qposadr[free[0]])
    seen_types = set()
    for frame, pose in enumerate(q):
        data.qpos[root_adr : root_adr + 7] = [*root_pos[frame], 1, 0, 0, 0]
        for name, value in zip(names, pose, strict=True):
            data.qpos[model.joint(name).qposadr[0]] = value
        mujoco.mj_forward(model, data)
        lows = []
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] == 0 or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
                continue
            kind = model.geom_type[gid]
            seen_types.add(kind)
            center, matrix = data.geom_xpos[gid], data.geom_xmat[gid].reshape(3, 3)
            size = model.geom_size[gid]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[gid]
                first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                low = center[2] + np.min(model.mesh_vert[first : first + count] @ matrix[2])
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                low = center[2] - size[0]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                low = center[2] - np.abs(matrix[2]) @ size
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                cosine = matrix[2, 2]
                low = center[2] - size[1] * abs(cosine) - size[0] * np.sqrt(max(0, 1 - cosine**2))
            else:
                raise AssertionError(f"Unhandled collision primitive {kind}")
            lows.append(low)
        np.testing.assert_allclose(clearance[frame], min(lows), atol=5e-6, rtol=0)
        np.testing.assert_allclose(com[frame], data.subtree_com[model.body("pelvis_link").id], atol=5e-6, rtol=0)
    assert seen_types == {int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_CYLINDER)}


def test_default_depth_mount_uses_the_preserved_passive_asset():
    from whole_body_tracking.tasks.supermimic.terrain_env_cfg import _body_path_in_usd, d415_sensor_cfg

    cfg = d415_sensor_cfg(resolve_mount=True)
    expected = _body_path_in_usd(str(A3U_PASSIVE_USD), "torso_Link", (("Physics", "mujoco"),))
    assert cfg.prim_path == "{ENV_REGEX_NS}/Robot/" + expected


def test_legacy_a3u_conversion_delegates_without_loading_kit():
    module = runpy.run_path(str(ROOT / "scripts/convert_urdf_to_usd.py"))
    with patch.object(sys, "argv", ["convert_urdf_to_usd.py", "--robot", "a3u"]), patch(
        "subprocess.run"
    ) as run:
        module["main"]()
    run.assert_called_once_with([sys.executable, str(ROOT / "scripts/build_a3u_rigid_asset.py")], check=True)
