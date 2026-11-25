r"""用途：
Checkpoint LR continuity and read-only Git provenance used by private deployments.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_resume_provenance.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from whole_body_tracking.rsl_rl.runners.on_policy_runner import OnPolicyRunner
from whole_body_tracking.rsl_rl.utils.utils import store_code_state


class ResumeProvenanceTest(unittest.TestCase):
    def test_resume_preserves_checkpoint_learning_rates(self):
        actor = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-5)
        critic = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)
        saved_actor, saved_critic = actor.state_dict(), critic.state_dict()
        saved_actor['param_groups'][0]['lr'] = 2.25e-5
        saved_critic['param_groups'][0]['lr'] = 4e-4
        state = {
            'model_state_dict': {}, 'actor_optimizer_state_dict': saved_actor,
            'critic_optimizer_state_dict': saved_critic, 'iter': 7000, 'infos': None,
        }
        runner = object.__new__(OnPolicyRunner)
        runner.device = "cpu"
        runner.alg = SimpleNamespace(
            actor_optimizer=actor, critic_optimizer=critic, learning_rate=2e-5,
            critic_learning_rate=3e-4, rnd=None,
            policy=SimpleNamespace(load_state_dict=lambda state: True),
            load_extra_state_dict=lambda state: None,
        )
        runner.empirical_normalization = False
        runner.num_steps_per_env = 24
        runner.disable_logs = True
        runner.env = SimpleNamespace(common_step_counter=0)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'checkpoint.pt'
            torch.save(state, checkpoint)
            runner.load(str(checkpoint))
        self.assertEqual(runner.alg.learning_rate, 2.25e-5)
        self.assertEqual(runner.alg.critic_learning_rate, 4e-4)
        self.assertEqual(runner.current_learning_iteration, 7000)
        self.assertEqual(runner.env.common_step_counter, 7000 * 24)
        command = SimpleNamespace(
            prepare_iteration=lambda _: False,
            validate_pool_checkpoint=lambda _: (_ for _ in ()).throw(ValueError("different topology")),
        )
        runner.env.command_manager = SimpleNamespace(active_terms=["motion"], get_term=lambda _: command)
        state["motion_pool"] = {"world_size": 16}
        with patch('torch.load', return_value=state), \
                patch('whole_body_tracking.utils.checkpoint_transaction.validate_resume_checkpoint', return_value={'sampling': True}), \
                self.assertRaisesRegex(ValueError, "different topology"):
            runner.load('checkpoint.pt')
        # One-GPU evaluation of a multi-node checkpoint must remain supported.
        with patch('torch.load', return_value=state):
            runner.load('checkpoint.pt', load_optimizer=False)

    def test_pool_checkpoint_stores_next_iteration_and_shared_contract(self):
        parameter = torch.nn.Parameter(torch.zeros(1))
        runner = object.__new__(OnPolicyRunner)
        runner.device = "cpu"
        runner.alg = SimpleNamespace(
            actor_optimizer=torch.optim.Adam([parameter]), critic_optimizer=torch.optim.Adam([parameter]),
            rnd=None, policy=torch.nn.Linear(1, 1), extra_state_dict=lambda: {},
        )
        runner.current_learning_iteration = 499
        runner.empirical_normalization = False
        runner.logger_type = "tensorboard"
        contract = {"catalogue_hash": "example", "world_size": 16, "seed": 42}
        command = SimpleNamespace(prepare_iteration=lambda _: False, pool_checkpoint_state=lambda: contract)
        runner.env = SimpleNamespace(command_manager=SimpleNamespace(active_terms=["motion"], get_term=lambda _: command))
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "model.pt")
            runner.save(path)
            state = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(state["iter"], 500)
            self.assertEqual(state["motion_pool"], contract)
            # v0 retains its existing checkpoint semantics and no pool payload.
            runner.env = SimpleNamespace()
            runner.save(path)
            state = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(state["iter"], 499)
            self.assertNotIn("motion_pool", state)

    def test_snapshot_keeps_commit_branch_status_diff_without_changing_git(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'gmt'
            root.mkdir()
            def git(*args):
                return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
            git('init', '-q', '-b', 'test-branch')
            script = root / 'train.py'
            script.write_text('before\n')
            git('add', 'train.py')
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                '-c', 'commit.gpgsign=false', 'commit', '-qm', 'initial')
            commit = git('rev-parse', 'HEAD')
            script.write_text('after\n')
            index_before = (root / '.git/index').read_bytes()
            files = store_code_state(str(Path(temporary) / 'logs'), [str(script)])
            snapshot = Path(files[0]).read_text()
            for content in [commit, 'test-branch', 'modified:', '-before', '+after']:
                self.assertIn(content, snapshot)
            self.assertEqual((root / '.git/index').read_bytes(), index_before)


if __name__ == '__main__':
    unittest.main()
