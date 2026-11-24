r"""用途：
Passive simulation coordinates must never enlarge the deployed actor protocol.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_passive_export.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from test_supermimic_gmt_export import checkpoint_fixture, sessions_for
from whole_body_tracking.supermimic.exporter import export_checkpoint, load_actor
from whole_body_tracking.supermimic.learning.config import GmtFallRecoverySuperMimicCfg, GmtSuperMimicCfg
from whole_body_tracking.supermimic.learning.gmt_models import GmtMotionPolicy
from whole_body_tracking.supermimic.mdp.gmt_state import GmtStateLayout, GmtTrackingMath
from whole_body_tracking.supermimic.protocol import GMT_FALL_RECOVERY_TASK, GMT_FLAT_TASK


def passive_checkpoint_fixture(path, *, fall_recovery=False):
    from whole_body_tracking.supermimic.mdp.passive_kinematics import PassiveA3UKinematics
    from whole_body_tracking.supermimic.mdp.recovery import RecoveryConfig, RecoveryTrackingMath

    fk = PassiveA3UKinematics()
    layout = GmtStateLayout(33, 14, active_joints=29, mass_bodies=34)
    recovery = RecoveryConfig()
    default = torch.zeros(33)
    # A nonzero passive default makes accidental export of all 33 coordinates
    # observable in the metadata, independently of the decoder's output shape.
    default[29:] = torch.tensor([0.01, -0.01, 0.02, -0.02])
    math_type = RecoveryTrackingMath if fall_recovery else GmtTrackingMath
    math = math_type(
        layout,
        default,
        torch.full((33,), -2.0),
        torch.full((33,), 2.0),
        kinematics=fk,
        **({"recovery": recovery} if fall_recovery else {}),
    )
    cfg_type = GmtFallRecoverySuperMimicCfg if fall_recovery else GmtSuperMimicCfg
    cfg = cfg_type(
        world_hidden=(32, 32),
        encoder_hidden=(32,),
        decoder_hidden=(32,),
        critic_hidden=(32,),
        compile_kernels=False,
        amp_dtype="none",
    )
    cfg.validate()
    actor = GmtMotionPolicy(math, cfg).eval()
    with torch.no_grad():
        actor.obs_norm.update(torch.randn(32, 93) + 0.3)
        actor.goal_norm.update(torch.randn(32, 640) - 0.2)
    contract = dict(
        task=GMT_FALL_RECOVERY_TASK if fall_recovery else GMT_FLAT_TASK,
        asset_hash=fk.asset_hash,
        joint_names=list(fk.joint_names[:29]),
        sim_joint_names=list(fk.joint_names),
        tracked_body_names=list(fk.body_names),
        action_scale=[0.25] * 29,
        passive_foot=True,
        fall_recovery=fall_recovery,
        state_dim=layout.state_dim,
        context_schema={"size": layout.context_dim},
        observation_dim=layout.observation_dim,
        goal_frame_dim=layout.goal_frame_dim,
        step_dt=math.dt,
        reward_body_velocity=math.reward_body_velocity,
    )
    if fall_recovery:
        contract["recovery"] = asdict(recovery)
    payload = dict(
        format_version=2,
        iteration=3,
        config=cfg.to_dict(),
        contract=contract,
        algorithm={"actor": actor.state_dict()},
    )
    torch.save(payload, path)
    return payload, actor


class PassiveExportTests(unittest.TestCase):
    def test_checkpoint_before_material_binding_repair_remains_exportable(self):
        from whole_body_tracking.supermimic.protocol import PASSIVE_MATERIAL_REPAIR_OLD

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            payload, actor = passive_checkpoint_fixture(checkpoint)
            payload["contract"]["asset_hash"] = PASSIVE_MATERIAL_REPAIR_OLD
            torch.save(payload, checkpoint)
            _, loaded, _ = load_actor(checkpoint)
            for key, value in actor.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[key], value)
            manifest = export_checkpoint(checkpoint)
            self.assertEqual(manifest["output_shape"], [1, 29])
            self.assertEqual(set(manifest["models"]), {"full", "encoder", "decoder"})

    def test_full_split_actor_and_checkpoint_roundtrip_preserve_29_action_protocol(self):
        for fall_recovery in (False, True):
            with self.subTest(fall_recovery=fall_recovery):
                self._check_full_split_actor_roundtrip(fall_recovery)

    def _check_full_split_actor_roundtrip(self, fall_recovery):
        from whole_body_tracking.supermimic.mdp.recovery import RecoveryTrackingMath

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = directory / "model_3.pt"
            payload, actor = passive_checkpoint_fixture(checkpoint, fall_recovery=fall_recovery)
            rng = torch.get_rng_state().clone()
            loaded_payload, loaded, math = load_actor(checkpoint)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            self.assertEqual(math.layout.state_dim, 108)
            self.assertEqual(math.layout.context_dim, 133)
            self.assertEqual(math.default_q.numel(), 33)
            self.assertIs(type(math), RecoveryTrackingMath if fall_recovery else GmtTrackingMath)
            self.assertEqual(payload["config"]["experiment_name"], (
                "a3u_flat_supermimic_gmt_fall_recovery" if fall_recovery else "a3u_flat_supermimic_gmt"
            ))
            self.assertEqual(loaded_payload["contract"], payload["contract"])
            for key, value in actor.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[key], value)
            manifest = export_checkpoint(checkpoint)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            self.assertEqual(manifest["input_shape"], [1, 1570])
            self.assertEqual(manifest["output_shape"], [1, 29])
            self.assertEqual(len(manifest["default_q"]), 29)
            self.assertEqual(len(manifest["contract"]["joint_names"]), 29)
            self.assertEqual(len(manifest["contract"]["sim_joint_names"]), 33)
            self.assertEqual(manifest["models"]["encoder"]["inputs"], {"cmd_flat": [1, 640]})
            self.assertEqual(manifest["models"]["encoder"]["output_shape"], [1, 40])
            self.assertEqual(
                manifest["models"]["decoder"]["inputs"], {"proprio_flat": [1, 930], "motion_token": [1, 40]}
            )
            sessions = sessions_for(directory / "exported", manifest)
            for scale in (0.0, 0.3, 2.0):
                history, goal = torch.randn(1, 930) * scale, torch.randn(1, 640) * scale
                with torch.no_grad():
                    expected = actor(history.reshape(1, 10, 93), goal).numpy()
                full = sessions["full"].run(None, {"observations": torch.cat((history, goal), -1).numpy()})[0]
                token = sessions["encoder"].run(None, {"cmd_flat": goal.numpy()})[0]
                split = sessions["decoder"].run(None, {"proprio_flat": history.numpy(), "motion_token": token})[0]
                self.assertEqual(full.shape, (1, 29))
                np.testing.assert_allclose(full, expected, rtol=2e-4, atol=2e-5)
                np.testing.assert_allclose(split, expected, rtol=2e-4, atol=2e-5)
            saved = json.loads((directory / "exported/policy.manifest.json").read_text())
            self.assertEqual(saved["contract"], manifest["contract"])

    def test_task_and_recovery_metadata_cannot_be_mixed_or_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            ordinary, _ = passive_checkpoint_fixture(checkpoint)
            recovery, _ = passive_checkpoint_fixture(checkpoint, fall_recovery=True)
            cases = []
            changed = copy.deepcopy(ordinary)
            changed["contract"]["recovery"] = recovery["contract"]["recovery"]
            cases.append(("ordinary recovery metadata", changed, "must not contain recovery"))
            changed = copy.deepcopy(ordinary)
            changed["contract"]["fall_recovery"] = True
            cases.append(("ordinary recovery flag", changed, "disagree"))
            for key in ("fall_recovery", "recovery", "passive_foot"):
                changed = copy.deepcopy(recovery)
                del changed["contract"][key]
                cases.append((f"missing {key}", changed, "disagree|requires passive"))
            changed = copy.deepcopy(recovery)
            changed["contract"]["recovery"] = {}
            cases.append(("incomplete recovery settings", changed, "Incomplete recovery contract"))
            for name, payload, message in cases:
                with self.subTest(name=name):
                    torch.save(payload, checkpoint)
                    with self.assertRaisesRegex(ValueError, message):
                        load_actor(checkpoint)

    def test_passive_checkpoint_rejects_wrong_actuated_order_or_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            payload, _ = passive_checkpoint_fixture(checkpoint)
            payload["contract"]["joint_names"][:2] = reversed(payload["contract"]["joint_names"][:2])
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "joint order"):
                load_actor(checkpoint)
            payload["contract"]["joint_names"] = payload["contract"]["sim_joint_names"][:29]
            payload["contract"]["asset_hash"] = "different asset"
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "asset differ"):
                load_actor(checkpoint)

    def test_old_29_coordinate_flat_checkpoint_remains_exportable(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "legacy.pt"
            _, actor, _ = checkpoint_fixture(checkpoint)
            _, loaded, math = load_actor(checkpoint)
            self.assertEqual(math.layout.state_dim, 100)
            self.assertEqual(math.layout.context_dim, 121)
            self.assertEqual(math.default_q.numel(), 29)
            for key, value in actor.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[key], value)
            manifest = export_checkpoint(checkpoint)
            self.assertEqual(manifest["input_shape"], [1, 1570])
            self.assertEqual(manifest["output_shape"], [1, 29])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
