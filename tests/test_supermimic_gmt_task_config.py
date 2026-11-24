r"""用途：
Config/manager regressions for new task IDs without launching simulation.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_gmt_task_config.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import copy
import unittest
from types import SimpleNamespace

import gymnasium as gym
import whole_body_tracking.tasks  # noqa: F401
from isaaclab.managers.manager_base import ManagerBase
from isaaclab.utils.string import string_to_callable
from whole_body_tracking.tasks.supermimic import gmt_mdp, mdp
from whole_body_tracking.tasks.supermimic.env_cfg import A3USuperMimicEnvCfg
from whole_body_tracking.tasks.supermimic.gmt_env import validate_gmt_physics
from whole_body_tracking.tasks.supermimic.gmt_env_cfg import (
    A3UGmtSuperMimicEnvCfg,
    A3UGmtSuperMimicFallRecoveryEnvCfg,
    A3UGmtSuperMimicTerrainEnvCfg,
)
from whole_body_tracking.tasks.supermimic.gmt_terrain import GmtSuperMimicTerrainImporter
from whole_body_tracking.tasks.supermimic.terrain_env_cfg import A3USuperMimicTerrainEnvCfg
from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets


class GmtTaskConfigTests(unittest.TestCase):
    def test_all_supermimic_presets_use_passive_foot_physics(self):
        for scene in ("Flat", "Terrain"):
            for suffix in ("-gmt", ""):
                task = f"Tracking-{scene}-A3U-SuperMimic{suffix}-v0"
                for override in ([], ["physics=newton_mjwarp"]):
                    with self.subTest(task=task, override=override):
                        cfg, _ = resolve_env_cfg_with_presets(task, override, agent_cfg_entry_point=None)
                        self.assertTrue(cfg.sim.physics.solver_cfg.use_mujoco_contacts)
                        if suffix:
                            self.assertIsNone(cfg.sim.physics.collision_cfg)
                            self.assertEqual(
                                cfg.sim.physics.solver_cfg.class_type,
                                "whole_body_tracking.supermimic.gmt_physics:NewtonGmtMJWarpManager",
                            )
                            self.assertEqual(cfg.sim.physics.class_type, cfg.sim.physics.solver_cfg.class_type)
                        self.assertEqual(cfg.sim.physics.num_substeps, 1)
                        passive = True
                        self.assertEqual((cfg.sim.dt, cfg.decimation), (0.001, 20) if passive else (0.005, 4))
                        if passive:
                            self.assertEqual(cfg.sim.physics.solver_cfg.njmax, 1024)
                            self.assertEqual(len(cfg.scene.robot.joint_ordering), 33)
                            self.assertEqual(len(cfg.actions.joint_pos.joint_names), 29)
                            self.assertEqual(len(cfg.commands.motion.reference_joint_names), 29)
                            self.assertTrue(cfg.sampler_numerical_safety)
                            self.assertFalse(cfg.fall_recovery)
                        self.assertEqual(
                            cfg.commands.motion.anchor_body_name, "torso_Link" if suffix else "pelvis_link"
                        )
                        expected = gmt_mdp if suffix else mdp
                        self.assertIs(cfg.observations.state.value.func, expected.state_observation)
                        self.assertIs(cfg.observations.context.value.func, expected.sim_context)

    def test_play_disables_randomization_without_mutating_other_task_instances(self):
        flat, depth = A3UGmtSuperMimicEnvCfg(), A3UGmtSuperMimicTerrainEnvCfg()
        old_flat, old_depth = A3USuperMimicEnvCfg(), A3USuperMimicTerrainEnvCfg()
        self.assertIs(string_to_callable(str(depth.scene.terrain.class_type)), GmtSuperMimicTerrainImporter)
        self.assertIs(string_to_callable(str(old_depth.scene.terrain.class_type)), GmtSuperMimicTerrainImporter)
        flat.play_mode()
        self.assertFalse(flat.push_enabled or flat.dynamics_randomization)
        self.assertIsNone(flat.events.recorded_dynamics)
        self.assertIsNone(flat.events.calibration_com)
        self.assertEqual(flat.events.friction.params["static_friction_range"], (1.0, 1.0))
        self.assertTrue(depth.push_enabled and depth.dynamics_randomization)
        depth.evaluation_mode()
        self.assertFalse(depth.push_enabled or depth.dynamics_randomization)
        self.assertIsNone(depth.events.recorded_dynamics)
        self.assertIsNone(depth.events.calibration_com)
        self.assertIsNone(depth.terminations.time_out)
        for cfg in (old_flat, old_depth):
            self.assertEqual(cfg.events.friction.params["static_friction_range"], (0.3, 1.2))
            self.assertFalse(hasattr(cfg.events, "recorded_dynamics"))
            self.assertIs(cfg.events.calibration_com.func, mdp.calibration_and_com)

    def test_fall_recovery_has_its_own_registration_and_config(self):
        ordinary = gym.spec("Tracking-Flat-A3U-SuperMimic-gmt-v0")
        recovery = gym.spec("Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0")
        self.assertEqual(recovery.entry_point, ordinary.entry_point)
        self.assertTrue(recovery.kwargs["env_cfg_entry_point"].endswith(":A3UGmtSuperMimicFallRecoveryEnvCfg"))
        self.assertTrue(recovery.kwargs["supermimic_cfg_entry_point"].endswith(":GmtFallRecoverySuperMimicCfg"))
        for override in ([], ["physics=newton_mjwarp"]):
            cfg, _ = resolve_env_cfg_with_presets(recovery.id, override, agent_cfg_entry_point=None)
            self.assertTrue(cfg.fall_recovery)
            self.assertTrue(cfg.passive_foot and cfg.sampler_numerical_safety)
            self.assertEqual(cfg.recovery_probability, 0.15)
            self.assertEqual(cfg.recovery_grace_s, 3.0)
            self.assertEqual((cfg.sim.dt, cfg.decimation), (0.001, 20))
            self.assertEqual(cfg.sim.physics.solver_cfg.njmax, 1024)
            self.assertEqual(len(cfg.scene.robot.joint_ordering), 33)
            self.assertEqual(len(cfg.actions.joint_pos.joint_names), 29)
            validate_gmt_physics(cfg)

    def test_ordinary_and_recovery_route_to_different_commands_rewards_and_terminations(self):
        from whole_body_tracking.tasks.supermimic import passive_mdp, recovery_mdp

        ordinary, recovery = A3UGmtSuperMimicEnvCfg(), A3UGmtSuperMimicFallRecoveryEnvCfg()
        self.assertFalse(ordinary.fall_recovery)
        self.assertTrue(recovery.fall_recovery)
        self.assertEqual(ordinary.commands.motion.class_type.__module__, passive_mdp.__name__)
        self.assertEqual(recovery.commands.motion.class_type.__module__, recovery_mdp.__name__)
        self.assertIs(ordinary.rewards.tracking.func, passive_mdp.capture_reward)
        self.assertIs(ordinary.terminations.fallen.func, passive_mdp.fallen)
        self.assertIs(recovery.rewards.tracking.func, recovery_mdp.capture_reward)
        self.assertIs(recovery.terminations.fallen.func, recovery_mdp.fallen)
        self.assertIsNot(ordinary.commands.motion, recovery.commands.motion)
        recovery.play_mode()
        self.assertEqual(recovery.recovery_probability, 0)
        self.assertTrue(recovery.fall_recovery)
        self.assertFalse(ordinary.fall_recovery)
        self.assertTrue(ordinary.push_enabled and ordinary.dynamics_randomization)

    def test_event_signatures_are_accepted_by_real_manager_validation(self):
        manager = SimpleNamespace(_env=SimpleNamespace(sim=SimpleNamespace(is_playing=lambda: False)))
        for cfg in (A3UGmtSuperMimicEnvCfg(), A3UGmtSuperMimicFallRecoveryEnvCfg(), A3UGmtSuperMimicTerrainEnvCfg()):
            for name in ("friction", "calibration_com", "recorded_dynamics", "push_countdown"):
                with self.subTest(cfg=type(cfg).__name__, name=name):
                    ManagerBase._resolve_common_term_cfg(
                        manager, name, copy.deepcopy(getattr(cfg.events, name)), min_argc=2
                    )

    def test_new_task_registrations_are_separate_from_existing_entries(self):
        for scene in ("Flat", "Terrain"):
            old = gym.spec(f"Tracking-{scene}-A3U-SuperMimic-v0")
            new = gym.spec(f"Tracking-{scene}-A3U-SuperMimic-gmt-v0")
            self.assertNotEqual(old.entry_point, new.entry_point)
            self.assertIn(".gmt_env:", new.entry_point)
            self.assertIn(".learning.config:", new.kwargs["supermimic_cfg_entry_point"])

    def test_new_tasks_reject_backend_and_integration_overrides(self):
        task = "Tracking-Flat-A3U-SuperMimic-gmt-v0"
        valid, _ = resolve_env_cfg_with_presets(task, agent_cfg_entry_point=None)
        validate_gmt_physics(valid)
        mutations = (
            lambda cfg: setattr(cfg.sim, "physics", object()),
            lambda cfg: setattr(cfg.sim.physics, "solver_cfg", object()),
            lambda cfg: setattr(cfg.sim.physics.solver_cfg, "use_mujoco_contacts", False),
            lambda cfg: setattr(cfg.sim.physics, "collision_cfg", object()),
            lambda cfg: setattr(cfg.sim.physics, "num_substeps", 2),
            lambda cfg: setattr(cfg.sim, "dt", 0.01),
            lambda cfg: setattr(cfg, "decimation", 2),
        )
        for change in mutations:
            cfg = copy.deepcopy(valid)
            change(cfg)
            with self.assertRaisesRegex(ValueError, "SuperMimic-gmt requires"):
                validate_gmt_physics(cfg)


if __name__ == "__main__":
    unittest.main()
