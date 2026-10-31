"""Checkpoint LR continuity and read-only Git provenance used by private deployments."""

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
        with patch('torch.load', return_value=state):
            runner.load('checkpoint.pt')
        self.assertEqual(runner.alg.learning_rate, 2.25e-5)
        self.assertEqual(runner.alg.critic_learning_rate, 4e-4)
        self.assertEqual(runner.current_learning_iteration, 7000)
        self.assertEqual(runner.env.common_step_counter, 7000 * 24)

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
