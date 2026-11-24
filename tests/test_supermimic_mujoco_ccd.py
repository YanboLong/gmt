r"""用途：
CUDA contact parity, including scratch reuse and the original overflow guard.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_mujoco_ccd.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    multiccd：是否启用多点连续碰撞检测。由 pytest 自动枚举，不是 CLI 参数。
    capacity：碰撞缓存容量，覆盖小容量溢出和正常容量。由 pytest 自动枚举，不是 CLI 参数。
    条件跳过说明：CUDA collision parity test。
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA collision parity test")


def test_heightfield_retains_upstream_workspace():
    from mujoco_warp._src.math import upper_trid_index
    from mujoco_warp._src.types import DisableBit, GeomType
    from whole_body_tracking.supermimic import mujoco_ccd

    count = [0] * (len(GeomType) * (len(GeomType) + 1) // 2)
    count[upper_trid_index(len(GeomType), GeomType.HFIELD.value, GeomType.MESH.value)] = 1
    model = SimpleNamespace(
        geom_pair_type_count=count,
        opt=SimpleNamespace(ccd_iterations=35, disableflags=int(DisableBit.MULTICCD)),
    )
    pairs = [(GeomType.HFIELD, GeomType.MESH)]
    with patch.object(mujoco_ccd, "upstream_convex_narrowphase") as original:
        mujoco_ccd.convex_narrowphase(model, None, None, pairs)
        original.assert_called_once_with(model, None, None, pairs)


def test_scoped_narrowphase_is_restored_on_solver_error():
    from mujoco_warp._src import collision_driver
    from whole_body_tracking.supermimic.gmt_physics import NewtonGmtMJWarpManager
    from whole_body_tracking.supermimic.mujoco_ccd import convex_narrowphase

    original = collision_driver.convex_narrowphase

    def fail(*args):
        assert collision_driver.convex_narrowphase is convex_narrowphase
        raise RuntimeError("solver error")

    with (
        patch.object(NewtonGmtMJWarpManager, "_solver", SimpleNamespace(step=fail)),
        pytest.raises(RuntimeError, match="solver error"),
    ):
        NewtonGmtMJWarpManager._step_solver(None, None, None, None, 0.005)
    assert collision_driver.convex_narrowphase is original


@pytest.mark.parametrize("multiccd", [False, True])
@pytest.mark.parametrize("capacity", [1, 512])
def test_contacts_match_upstream_with_reused_scratch(multiccd, capacity):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from mujoco_warp._src import collision_convex, collision_driver
    from whole_body_tracking.supermimic import mujoco_ccd

    wp.init()
    mesh = (
        '<mesh name="cube" vertex="-.1 -.1 -.1 .1 -.1 -.1 -.1 .1 -.1 .1 .1 -.1 '
        '-.1 -.1 .1 .1 -.1 .1 -.1 .1 .1 .1 .1 .1"/>'
    )
    geoms = '<geom type="mesh" mesh="cube"/>'
    bodies = "".join(
        f'<body pos="{x} 0 .1"><freejoint/>{geoms if i % 2 else '<geom type="box" size=".1 .1 .1"/>'}</body>'
        for i, x in enumerate((0, 0.15, 0.3, 0.45))
    )
    model = mujoco.MjModel.from_xml_string(f"<mujoco><asset>{mesh}</asset><worldbody>{bodies}</worldbody></mujoco>")
    if not multiccd:
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    data = mujoco.MjData(model)
    with wp.ScopedDevice("cuda:0"):
        wm = mjw.put_model(model)
        results = []
        for optimized in (False, True):
            wd = mjw.put_data(model, data, nworld=64, nconmax=64, naccdmax=capacity)
            scope = (
                patch.object(collision_driver, "convex_narrowphase", mujoco_ccd.convex_narrowphase)
                if optimized
                else contextlib.nullcontext()
            )
            # Force more candidates than threads to exercise slot reuse, not
            # merely the first iteration of each grid-stride loop.
            with (
                scope,
                patch.object(mujoco_ccd, "_ccd_grid_size", return_value=64),
                patch.object(collision_convex, "_ccd_grid_size", return_value=64),
            ):
                mjw.forward(wm, wd)
            wp.synchronize()
            count = int(wd.nacon.numpy()[0])
            contacts = np.column_stack(
                (
                    wd.contact.worldid.numpy()[:count],
                    wd.contact.geom.numpy()[:count],
                    wd.contact.dist.numpy()[:count],
                    wd.contact.pos.numpy()[:count],
                    wd.contact.frame.numpy()[:count].reshape(count, 9),
                )
            )
            results.append((contacts, wd.overflow.numpy()))
        if capacity == 1:
            # Which world wins an atomic slot is deliberately unspecified.
            from mujoco_warp._src.types import OverflowType

            assert np.any(results[0][1] & int(OverflowType.CCD))
            assert np.any(results[1][1] & int(OverflowType.CCD))
        else:
            assert not results[0][1].any() and not results[1][1].any()
            for contacts, _ in results:
                contacts[:] = contacts[np.lexsort(contacts[:, :7].T[::-1])]
            np.testing.assert_allclose(results[1][0], results[0][0], rtol=1e-5, atol=1e-6)
