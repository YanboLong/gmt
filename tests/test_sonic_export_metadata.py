r"""用途：
Offline export must preserve the actual trained action order.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_sonic_export_metadata.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gmt_sonic_export", ROOT / "scripts/rsl_rl/export_sonic_onnx.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def test_offline_export_rebuilds_gated_sonic_policy_from_checkpoint():
    architecture = dict(
        proprio_dim=3, history_length=2, cmd_per_frame_dim=4, cmd_window_len=2,
        token_dim=4, actor_hidden_dims=[12, 8], robot_encoder_hidden_dims=[11, 7],
        motion_ref_decoder_hidden_dims=[9, 6], critic_hidden_dims=[10],
    )
    original = export.SonicRobotMotionActorCritic(
        num_actor_obs=14, num_critic_obs=15, num_actions=2,
        enable_motion_reconstruction=True, **architecture,
    ).eval()
    cfg = SimpleNamespace(policy=SimpleNamespace(
        class_name="SonicRobotMotionActorCritic", enable_motion_reconstruction=False, **architecture,
    ))

    rebuilt = export._build_sonic_policy(cfg, original.state_dict())

    with torch.inference_mode():
        obs = torch.randn(4, 14)
        token = original.encode_robot_motion_token(obs[:, 6:])
        torch.testing.assert_close(rebuilt.act_inference(obs), original.act_inference(obs), rtol=0, atol=0)
        torch.testing.assert_close(
            rebuilt.decode_robot_motion_command(token), original.decode_robot_motion_command(token), rtol=0, atol=0,
        )


class SonicExportMetadataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.args = SimpleNamespace(joint_names_file=None, reference_onnx=None, env_yaml=None)
        self.entry = export._resolve_agent_cfg_entry(None, None)

    def resolve(self, payload=None, count=29, entry=None):
        return export._resolve_deploy_joint_names(
            self.args, payload or {}, self.path / "model.pt", entry or self.entry, count
        )

    def test_default_reads_a3u_task_order_without_simulator(self):
        names, source = self.resolve()
        self.assertEqual(export.DEFAULT_TASK_NAME, "Tracking-Flat-A3U-Sonic-v0")
        self.assertEqual(len(names), 29)
        self.assertEqual(names[8], "waist_pitch_joint")
        self.assertEqual(names[-1], "right_wrist_yaw_joint")
        self.assertIn("task robot configuration", source)

    def test_saved_environment_order_overrides_current_task(self):
        names = list(reversed(export._task_joint_names(self.entry)))
        params = self.path / "params"
        params.mkdir()
        (params / "env.yaml").write_text(
            "scene:\n  robot:\n    class_type: !!python/name:unavailable.Class ''\n    joint_ordering:\n"
            + "".join(f"    - {name}\n" for name in names)
            + "    body_ordering: null\n"
        )
        actual, source = self.resolve()
        self.assertEqual(actual, names)
        self.assertIn("joint_ordering", source)

    def test_checkpoint_metadata_preserves_non_a3u_joint_order(self):
        names = ["custom_right", "custom_left"]
        actual, source = self.resolve({"metadata": {"joint_names": names}}, count=2, entry="custom:Cfg")
        self.assertEqual(actual, names)
        self.assertEqual(source, "checkpoint metadata.joint_names")

    def test_saved_passive_simulation_order_exports_only_selected_actions(self):
        names = export._task_joint_names(self.entry)
        params = self.path / "params"
        params.mkdir()
        (params / "env.yaml").write_text(
            "scene:\n  robot:\n    joint_ordering:\n"
            + "".join(f"    - {name}\n" for name in [*names, "left_foot_forefoot_joint", "left_foot_toe_joint",
                                                       "right_foot_forefoot_joint", "right_foot_toe_joint"])
            + "actions:\n  joint_pos:\n    preserve_order: true\n    joint_names:\n"
            + "".join(f"    - {name}\n" for name in names)
        )
        actual, source = self.resolve()
        self.assertEqual(actual, names)
        self.assertIn("saved action order", source)

    def test_explicit_names_override_checkpoint(self):
        path = self.path / "joints.txt"
        path.write_text("right\nleft\n")
        self.args.joint_names_file = path
        names, _ = self.resolve({"contract": {"joint_names": ["left", "right"]}}, count=2)
        self.assertEqual(names, ["right", "left"])

    def test_ambiguous_order_and_invalid_metadata_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "joint_ordering"):
            self.resolve(count=2, entry="custom:Cfg")
        for names in (["left"], ["left", "left"], ["left", 2]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.resolve({"contract": {"joint_names": names}}, count=2)


if __name__ == "__main__":
    unittest.main()
