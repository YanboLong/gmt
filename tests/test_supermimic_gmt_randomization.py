r"""用途：
CPU checks for named physical DR and pre-physics velocity-kick bookkeeping.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_gmt_randomization.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import ast
import types
import unittest
from pathlib import Path

import torch
from test_supermimic_depth_algorithm import literal, module

randomization = module("mdp.gmt_randomization")
StateLayout = module("mdp.gmt_state").GmtStateLayout
SOURCE = Path(__file__).resolve().parents[1] / "source/whole_body_tracking/whole_body_tracking"


def load_adapter_functions():
    """Exercise production adapter functions against an explicit physics-buffer mock."""
    tree = ast.parse((SOURCE / "tasks/supermimic/gmt_mdp.py").read_text())
    names = {"mass_body_names", "_env_ids", "_read_dynamics", "recorded_dynamics", "reset_push", "apply_physical_push"}
    namespace = {
        "torch": torch,
        "BODY_ORDER": literal(SOURCE / "robots/a3u.py", "BODY_ORDER"),
        "mdp": types.SimpleNamespace(tensor=lambda value: value),
        "sim_context": lambda env: env.context,
        "tracking_math": lambda env: env.math,
        "sample_dynamics": randomization.sample_dynamics,
        "physical_log_ratios": randomization.physical_log_ratios,
        "sample_push_countdown": randomization.sample_push_countdown,
        "advance_push": randomization.advance_push,
    }
    exec(
        compile(
            ast.Module([node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], []),
            "gmt_mdp.py",
            "exec",
        ),
        namespace,
    )
    return types.SimpleNamespace(**{name: namespace[name] for name in names})


adapter = load_adapter_functions()


class Robot:
    def __init__(self, count=4):
        # Reverse the physics ordering and retain an extra, unrandomized link.
        self.body_names = ["fixed_camera_link", *reversed(literal(SOURCE / "robots/a3u.py", "BODY_ORDER"))]
        self.joint_names = literal(SOURCE / "robots/a3u_names.py", "JOINT_ORDER")
        self.data = types.SimpleNamespace(
            body_mass=torch.ones(count, 31),
            body_inertia=torch.ones(count, 31, 9),
            joint_armature=torch.ones(count, 29),
            joint_friction_coeff=torch.full((count, 29), 0.2),
            joint_viscous_friction_coeff=torch.full((count, 29), 0.1),
            root_link_vel_w=torch.zeros(count, 6),
        )
        self.data.joint_armature[:, 0] = 0
        self.data.joint_friction_coeff[:, 1] = 0  # Viscous-only joint still carries its random ratio.
        self.data.joint_friction_coeff[:, 2] = 0
        self.data.joint_viscous_friction_coeff[:, 2] = 0

    def set_masses_index(self, *, masses, body_ids, env_ids):
        self.data.body_mass[env_ids[:, None].long(), body_ids.long()] = masses

    def set_inertias_index(self, *, inertias, body_ids, env_ids):
        self.data.body_inertia[env_ids[:, None].long(), body_ids.long()] = inertias

    def write_joint_armature_to_sim_index(self, *, armature, env_ids):
        self.data.joint_armature[env_ids.long()] = armature

    def write_joint_friction_coefficient_to_sim_index(
        self, *, joint_friction_coeff, env_ids, joint_viscous_friction_coeff=None
    ):
        self.data.joint_friction_coeff[env_ids.long()] = joint_friction_coeff
        if joint_viscous_friction_coeff is not None:
            self.data.joint_viscous_friction_coeff[env_ids.long()] = joint_viscous_friction_coeff

    def write_root_link_velocity_to_sim_index(self, *, root_velocity, env_ids):
        self.data.root_link_vel_w[env_ids.long()] = root_velocity


def environment(count=4):
    return types.SimpleNamespace(
        scene={"robot": Robot(count)},
        cfg=types.SimpleNamespace(
            dynamics_randomization=True,
            gmt_dynamics=randomization.DEFAULT_DYNAMICS_RANGES,
            push_enabled=True,
            push_velocity=(0.5, 0.5, 0.2, 0.52, 0.52, 0.78),
            push_interval_s=(3.0, 5.0),
        ),
        num_envs=count,
        device="cpu",
        step_dt=0.02,
        context=torch.zeros(count, 121),
        math=types.SimpleNamespace(layout=StateLayout()),
    )


class GmtRandomizationTests(unittest.TestCase):
    def test_passive_foot_randomization_records_all_coordinates_and_native_damping(self):
        from whole_body_tracking.robots.a3u_passive import SIM_BODY_ORDER, SIM_JOINT_ORDER

        env = environment()
        env.cfg.passive_foot = True
        env.math.layout = StateLayout(33, 14, mass_bodies=34)
        env.context = torch.zeros(env.num_envs, 133)
        robot = env.scene["robot"]
        robot.body_names = ["fixed_camera_link", *reversed(SIM_BODY_ORDER)]
        robot.joint_names = list(SIM_JOINT_ORDER)
        robot.data.body_mass = torch.ones(env.num_envs, 35)
        robot.data.body_inertia = torch.ones(env.num_envs, 35, 9)
        robot.data.joint_armature = torch.full((env.num_envs, 33), 0.001)
        robot.data.joint_friction_coeff = torch.full((env.num_envs, 33), 0.2)
        robot.data.joint_friction_coeff[:, 29:] = 0
        robot.data.joint_viscous_friction_coeff = torch.full((env.num_envs, 33), 0.1)
        adapter.recorded_dynamics(env, None)
        layout = env.math.layout
        ordered = [robot.body_names.index(name) for name in SIM_BODY_ORDER]
        torch.testing.assert_close(env.context[:, layout.context_mass].exp(), robot.data.body_mass[:, ordered])
        torch.testing.assert_close(env.context[:, layout.context_armature].exp(), robot.data.joint_armature / 0.001)
        torch.testing.assert_close(
            env.context[:, layout.context_joint_friction][:, 29:].exp(),
            robot.data.joint_viscous_friction_coeff[:, 29:] / 0.1,
        )
        self.assertEqual(env.context.shape[-1], 133)

    def test_physical_properties_and_context_follow_names(self):
        torch.manual_seed(21)
        env = environment()
        adapter.recorded_dynamics(env, None)
        robot = env.scene["robot"]
        ordered = torch.tensor([robot.body_names.index(name) for name in env.gmt_mass_body_names])
        torch.testing.assert_close(env.context[:, 33:63].exp(), robot.data.body_mass[:, ordered])
        torch.testing.assert_close(
            robot.data.body_inertia[:, ordered], robot.data.body_mass[:, ordered, None].expand(-1, -1, 9)
        )
        torch.testing.assert_close(robot.data.body_mass[:, 0], torch.ones(env.num_envs))
        torch.testing.assert_close(env.context[:, 63], torch.zeros(env.num_envs))
        torch.testing.assert_close(env.context[:, 93].exp(), robot.data.joint_viscous_friction_coeff[:, 1] / 0.1)
        torch.testing.assert_close(env.context[:, 94], torch.zeros(env.num_envs))
        self.assertEqual(max(env.gmt_dynamics_readback_error.values()), 0.0)

    def test_repeat_randomization_uses_saved_nominal_and_subset(self):
        env = environment()
        adapter.recorded_dynamics(env, None)
        before = env.scene["robot"].data.body_mass.clone()
        fixed = {name: (1.0, 1.0) for name in randomization.DEFAULT_DYNAMICS_RANGES}
        fixed["wrist_payload"] = (0.0, 0.0)
        env.cfg.gmt_dynamics = fixed
        adapter.recorded_dynamics(env, torch.tensor([1, 3]))
        torch.testing.assert_close(env.scene["robot"].data.body_mass[[1, 3]], torch.ones(2, 31))
        torch.testing.assert_close(env.scene["robot"].data.body_mass[[0, 2]], before[[0, 2]])
        torch.testing.assert_close(env.context[[1, 3], 33:], torch.zeros(2, 88))

    def test_failed_physics_write_is_detected(self):
        env = environment()
        env.scene["robot"].set_masses_index = lambda **kwargs: None
        with self.assertRaisesRegex(RuntimeError, "mass randomization did not reach"):
            adapter.recorded_dynamics(env, None)

    def test_prephysics_kick_preserves_source_state_and_countdown(self):
        torch.manual_seed(4)
        env = environment()
        env.gmt_push_countdown = torch.tensor([1, 2, 151, 250])
        state = torch.zeros(4, env.math.layout.state_dim)
        state[:, 64] = 1
        before = state.clone()
        push, countdown = adapter.apply_physical_push(env, state)
        torch.testing.assert_close(countdown, torch.tensor([1, 2, 151, 250]))
        torch.testing.assert_close(push[1:], torch.zeros(3, 6))
        torch.testing.assert_close(env.scene["robot"].data.root_link_vel_w, push)
        torch.testing.assert_close(state, before)
        self.assertTrue(env.gmt_push_readback_verified)
        self.assertTrue(150 <= env.gmt_push_countdown[0] <= 250)
        torch.testing.assert_close(env.gmt_push_countdown[1:], torch.tensor([1, 150, 249]))
        shifted = randomization.apply_velocity_push(state, push, env.math.layout)
        torch.testing.assert_close(env.math.layout.unpack(shifted)[2][:, 7:], push)

    def test_reset_schedule_and_disabled_eval(self):
        env = environment()
        adapter.reset_push(env, None)
        self.assertTrue(bool(((env.gmt_push_countdown >= 150) & (env.gmt_push_countdown <= 250)).all()))
        env.cfg.push_enabled = False
        adapter.reset_push(env, [0, 1, 2, 3])
        push, countdown = adapter.apply_physical_push(env, torch.zeros(4, 100))
        self.assertFalse(bool(push.any() or countdown.any()))

    def test_imagination_and_real_helpers_use_same_schedule(self):
        initial = torch.tensor([1, 2, 10, 200])
        torch.manual_seed(12)
        env = environment()
        env.gmt_push_countdown = initial.clone()
        real_push, _ = adapter.apply_physical_push(env, torch.zeros(4, 100))
        torch.manual_seed(12)
        imagined_push, imagined_countdown = randomization.advance_push(initial)
        torch.testing.assert_close(real_push, imagined_push)
        torch.testing.assert_close(env.gmt_push_countdown, imagined_countdown)

    def test_both_env_steps_preserve_pre_reset_disturbance_and_terrain_identity(self):
        source = ast.parse((SOURCE / "tasks/supermimic/gmt_env.py").read_text())
        step_class = next(
            node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "_RecordedPushStep"
        )

        def manager_step(env, action):
            # This is the exact boundary used by the real reward callback:
            # physics first, terminal transition capture, automatic reset last.
            pushed = randomization.apply_velocity_push(env.state, env.supermimic_transition["push"], env.math.layout)
            torch.testing.assert_close(
                env.scene["robot"].data.root_link_vel_w, env.math.layout.unpack(pushed)[2][:, 7:]
            )
            env.supermimic_transition.update(
                action=action.clone(),
                next_state=pushed,
                reward=torch.ones(4),
                terminated=torch.zeros(4, dtype=torch.bool),
                truncated=torch.ones(4, dtype=torch.bool),
            )
            env.context.fill_(9)
            env.terrain_ids.fill_(7)
            if hasattr(env.command, "reference_origin"):
                env.command.reference_origin.fill_(8)
            env.supermimic_termination_reasons = {}
            return {}, None, torch.zeros(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool), {}

        namespace = {
            "torch": torch,
            "gmt_mdp": types.SimpleNamespace(
                state_observation=lambda env: env.state,
                sim_context=lambda env: env.context,
                apply_physical_push=adapter.apply_physical_push,
            ),
            "terrain_mdp": types.SimpleNamespace(current_terrain_ids=lambda env: env.terrain_ids),
            "ManagerBasedRLEnv": types.SimpleNamespace(step=manager_step),
        }
        exec(compile(ast.Module([step_class], []), "gmt_env.py", "exec"), namespace)
        for terrain in (False, True):
            with self.subTest(terrain=terrain):
                env = object.__new__(namespace["_RecordedPushStep"])
                env.__dict__.update(vars(environment()))
                env.state = torch.zeros(4, 100)
                env.gmt_push_countdown = torch.tensor([1, 5, 150, 250])
                env.terrain_ids = torch.arange(4)
                env.command = types.SimpleNamespace(
                    fresh_reset=torch.zeros(4, dtype=torch.bool),
                    motion_indices=torch.arange(4),
                    time_steps=torch.full((4,), 6),
                )
                if terrain:
                    env.command.reference_origin = torch.zeros(4, 7)
                env.command_manager = types.SimpleNamespace(get_term=lambda _, command=env.command: command)
                env.step(torch.ones(4, 29))
                self.assertEqual(env.supermimic_transition["context"].shape[-1], 121)
                self.assertFalse(bool(env.supermimic_transition["state"].any()))
                self.assertFalse(bool(env.supermimic_transition["context"].any()))
                torch.testing.assert_close(env.supermimic_transition["push_countdown"], torch.tensor([1, 5, 150, 250]))
                if terrain:
                    torch.testing.assert_close(env.supermimic_terrain_transition["terrain_id"], torch.arange(4))
                    self.assertFalse(bool(env.supermimic_terrain_transition["reference_origin"].any()))


if __name__ == "__main__":
    unittest.main()
