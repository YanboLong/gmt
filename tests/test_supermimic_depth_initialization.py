r"""用途：
Flat policy transfer must preserve behavior and reject incompatible contracts.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_depth_initialization.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
"""

from dataclasses import asdict, fields

import pytest
import torch
from test_supermimic_depth_algorithm import fixture, module


def flat_checkpoint(tmp_path):
    depth, replay, bank = fixture()
    cls = module("learning.config").SuperMimicCfg
    values = asdict(depth.cfg)
    cfg = cls(**{f.name: values[f.name] for f in fields(cls)})
    flat = module("learning.algorithm").SuperMimic(depth.math, cfg)
    contract = {
        "task": "Tracking-Flat-A3U-SuperMimic-v0",
        "asset_hash": depth.math.kinematics.asset_hash,
        "joint_names": list(depth.math.kinematics.joint_names),
        "step_dt": depth.math.dt,
    }
    payload = dict(format_version=2, config=asdict(cfg), contract=contract, algorithm=flat.state_dict())
    path = tmp_path / "flat.pt"
    torch.save(payload, path)
    return depth, flat, replay, bank, path, payload


def test_flat_transfer_preserves_actor_world_and_critic(tmp_path):
    depth, flat, replay, bank, path, payload = flat_checkpoint(tmp_path)
    depth.initialize_flat(path, payload["contract"])
    seed = replay.seeds(2, depth.cfg.history_length, "cpu")
    depth.prepare_seed(seed, bank)
    refs, _ = bank.frames(seed["motion"], seed["frame"], depth.cfg.future_frames + 1)
    goal = depth.math.goal(refs[:, 0], refs[:, 1:])
    terrain = torch.randn(2, depth.actor.terrain_dim)
    action = flat.actor(seed["history"], goal)
    torch.testing.assert_close(depth.actor(seed["history"], goal, terrain), action)
    torch.testing.assert_close(
        depth.world(seed["state"], action, seed["context"], terrain),
        flat.world(seed["state"], action, seed["context"]),
    )
    features = depth.math.critic_features(seed["state"], refs[:, 0], goal, seed["context"])
    torch.testing.assert_close(depth.critic(features, terrain), flat.critic(features))


def test_rejects_joint_order_and_architecture_before_mutating_weights(tmp_path):
    depth, _, _, _, path, payload = flat_checkpoint(tmp_path)
    before = {name: value.clone() for name, value in depth.actor.state_dict().items()}
    wrong = dict(payload["contract"], joint_names=list(reversed(payload["contract"]["joint_names"])))
    with pytest.raises(ValueError, match="contract mismatch"):
        depth.initialize_flat(path, wrong)
    payload["config"]["history_length"] += 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="history_length"):
        depth.initialize_flat(path)
    for name, value in depth.actor.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
