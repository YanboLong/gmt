r"""用途：
Nominal physics identity must survive DR and detect changed robot presets.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_gmt_contract.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import ast
import copy
import json
import types
import unittest

import torch
from test_supermimic_depth_algorithm import SOURCE, literal, module

contract = module("protocol")
BODY_ORDER = literal(SOURCE / "robots/a3u.py", "BODY_ORDER")
JOINT_ORDER = literal(SOURCE / "robots/a3u_names.py", "JOINT_ORDER")


class NominalRobot:
    def __init__(self, count=3):
        self.joint_names = JOINT_ORDER
        self.body_names = ["camera_fixed_link", *reversed(BODY_ORDER)]
        joints, bodies = len(JOINT_ORDER), len(self.body_names)
        self.data = types.SimpleNamespace(
            default_joint_pos=torch.zeros(count, joints),
            joint_stiffness=torch.full((count, joints), 80.0),
            joint_damping=torch.full((count, joints), 3.0),
            joint_armature=torch.full((count, joints), 0.015),
            joint_friction_coeff=torch.full((count, joints), 0.3),
            joint_viscous_friction_coeff=torch.full((count, joints), 0.1),
            joint_effort_limits=torch.full((count, joints), 100.0),
            joint_vel_limits=torch.full((count, joints), 20.0),
            joint_pos_limits=torch.tensor([-2.0, 2.0]).expand(count, joints, -1).clone(),
            soft_joint_pos_limits=torch.tensor([-1.8, 1.8]).expand(count, joints, -1).clone(),
            body_mass=torch.arange(1, bodies + 1, dtype=torch.float32).expand(count, -1).clone(),
            body_inertia=torch.eye(3).reshape(1, 1, 9).expand(count, bodies, -1).clone(),
            body_com_pose_b=torch.tensor([0.01, 0.02, 0.03, 0, 0, 0, 1]).expand(count, bodies, -1).clone(),
        )


def environment(*, play=False):
    return types.SimpleNamespace(
        scene={"robot": NominalRobot(1 if play else 3)},
        command_manager=types.SimpleNamespace(
            get_term=lambda _: types.SimpleNamespace(cfg=types.SimpleNamespace(play_mode=play))
        ),
    )


def load_contract_functions():
    """Use production runner comparison without importing the Isaac task registry."""
    namespace = {}
    tree = ast.parse((SOURCE / "supermimic/runner.py").read_text())
    exec(
        compile(
            ast.Module(
                [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "validate_contract"],
                [],
            ),
            "runner.py",
            "exec",
        ),
        namespace,
    )
    return namespace["validate_contract"]


validate_contract = load_contract_functions()


class GmtContractTests(unittest.TestCase):
    def test_material_binding_repair_accepts_only_the_verified_asset_pair(self):
        from whole_body_tracking.supermimic.protocol import (
            PASSIVE_MATERIAL_REPAIR_NEW, PASSIVE_MATERIAL_REPAIR_OLD,
        )

        actual = {"asset_hash": PASSIVE_MATERIAL_REPAIR_NEW, "step_dt": .02}
        saved = {"asset_hash": PASSIVE_MATERIAL_REPAIR_OLD, "step_dt": .02}
        validate_contract(actual, saved)
        for changed in (
            dict(actual, asset_hash="different asset"),
            dict(actual, step_dt=.01),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_contract(changed, saved)
        with self.assertRaises(ValueError):
            validate_contract(saved, actual)

    def test_train_snapshot_matches_play_after_randomization_and_resets(self):
        train, play = environment(), environment(play=True)
        train.gmt_nominal_robot_contract = contract.snapshot_nominal_robot(train.scene["robot"], BODY_ORDER)
        baseline = copy.deepcopy(train.gmt_nominal_robot_contract)
        for value in vars(train.scene["robot"].data).values():
            value.add_(0.2)  # All actual properties now differ, including reset target offsets.
        train_contract = contract.nominal_robot_contract(train, BODY_ORDER)
        play_contract = contract.nominal_robot_contract(play, BODY_ORDER)
        validate_contract({"nominal_robot": train_contract}, {"nominal_robot": play_contract})
        self.assertEqual(train_contract, baseline)
        self.assertEqual(json.loads(json.dumps(train_contract)), baseline)
        train_contract["joint_parameters"]["joint_damping"][0] = -1
        self.assertEqual(train.gmt_nominal_robot_contract, baseline)

    def test_nominal_physics_differences_reject_checkpoint(self):
        old = contract.nominal_robot_contract(environment(play=True), BODY_ORDER)
        # None of these edits changes the URDF/USD asset hash or action scale.
        for name in (
            "default_joint_pos", "joint_stiffness", "joint_damping", "joint_armature",
            "joint_friction_coeff", "joint_viscous_friction_coeff", "joint_effort_limits",
            "joint_vel_limits", "joint_pos_limits", "soft_joint_pos_limits",
            "body_mass", "body_inertia", "body_com_pose_b",
        ):
            with self.subTest(parameter=name):
                play = environment(play=True)
                getattr(play.scene["robot"].data, name).add_(0.01)
                actual = contract.nominal_robot_contract(play, BODY_ORDER)
                with self.assertRaisesRegex(ValueError, "nominal_robot"):
                    validate_contract({"nominal_robot": actual}, {"nominal_robot": old})

    def test_named_body_order_and_proxy_buffers(self):
        robot = NominalRobot()
        robot.data.joint_damping = types.SimpleNamespace(torch=robot.data.joint_damping)
        actual = contract.snapshot_nominal_robot(robot, BODY_ORDER)
        self.assertEqual(actual["body_names"], BODY_ORDER)
        self.assertEqual(actual["body_parameters"]["body_mass"], list(range(31, 1, -1)))
        self.assertEqual(actual["joint_parameters"]["joint_damping"], [3.0] * 29)

    def test_training_cannot_silently_snapshot_already_randomized_state(self):
        with self.assertRaisesRegex(RuntimeError, "before DR"):
            contract.nominal_robot_contract(environment(), BODY_ORDER)
        robot = NominalRobot()
        robot.data.joint_armature[1, 0] *= 2
        with self.assertRaisesRegex(ValueError, "joint_armature.*before DR"):
            contract.snapshot_nominal_robot(robot, BODY_ORDER)


if __name__ == "__main__":
    unittest.main()
