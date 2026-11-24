r"""用途：
Exercise real rsync filters: tracked artifacts, ignored outputs and CPFS links.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_dsw_sync_filters.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import sync_dsw
import _dsw_remote


class SyncFiltersTest(unittest.TestCase):
    def test_custom_destination_is_used_for_code_git_and_verification(self):
        destination = '/mnt/workspace/yanbo/src/gmt/test_32_gpu/test02/'
        self.assertEqual(sync_dsw.rsync_args(destination, 'includes')[-1], 'dsw-580:' + destination)
        self.assertEqual(sync_dsw.rsync_args(destination, 'includes', git_snapshot=Path('/tmp/snapshot'))[-1],
                         'dsw-580:' + destination + '.git/')
        with patch.object(sync_dsw.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')) as run:
            sync_dsw.verify('includes', destination)
        self.assertEqual(run.call_args.args[0][-1], 'dsw-580:' + destination)
        self.assertIn('--dry-run', run.call_args.args[0])

    def test_tracked_artifact_and_deletion_without_touching_cpfs(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, target, shared = [base / name for name in ('source', 'target', 'shared')]
            for path in (source, target, shared, source / 'tmp', target / 'source', target / 'tmp'):
                path.mkdir(parents=True, exist_ok=True)
            subprocess.run(['git', 'init', '-q', str(source)], check=True)
            (source / 'tmp/tracked.txt').write_text('tracked artifact')
            (source / 'tmp/ignored.txt').write_text('do not copy')
            (source / 'new.py').write_text('new source')
            (target / 'source/removed.py').write_text('obsolete source')
            (target / 'tmp/retired.txt').write_text('old tracked artifact')
            subprocess.run(['git', '-C', str(source), 'add', 'tmp/tracked.txt'], check=True)
            for name in ('data', 'logs'):
                (source / name).mkdir()
                (source / name / 'local-only').write_text('do not copy')
                (shared / name).mkdir()
                (shared / name / 'keep').write_text('preserve')
                (target / name).symlink_to(shared / name)
            includes = base / 'includes'
            with patch.object(sync_dsw, 'ROOT', source):
                includes.write_text(sync_dsw.tracked_includes())
            subprocess.run([
                'rsync', '-ac', '--delete-delay', f'--include-from={includes}',
                '--filter=H /tmp/***', '--filter=R /tmp/***',
                f'--exclude-from={ROOT / "tools/dsw-sync.exclude"}', f'{source}/', f'{target}/',
            ], check=True)
            self.assertEqual((target / 'tmp/tracked.txt').read_text(), 'tracked artifact')
            self.assertFalse((target / 'tmp/ignored.txt').exists())
            self.assertFalse((target / 'tmp/retired.txt').exists())
            self.assertEqual((target / 'new.py').read_text(), 'new source')
            self.assertFalse((target / 'source/removed.py').exists())
            self.assertFalse((target / '.git').exists())
            for name in ('data', 'logs'):
                self.assertTrue((target / name).is_symlink())
                self.assertEqual((shared / name / 'keep').read_text(), 'preserve')
                self.assertFalse((shared / name / 'local-only').exists())

    def test_shallow_snapshot_preserves_head_branch_and_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source, target = base / 'source', base / 'target'
            source.mkdir()
            def git(*args):
                return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()
            git('init', '-q', '-b', 'test-branch')
            (source / '.gitignore').write_text((ROOT / '.gitignore').read_text())
            git('add', '.gitignore')
            for name in ('data', 'logs'):
                (source / name).mkdir()
                (source / name / 'keep').write_text('not part of Git')
            for revision in ('first', 'second', 'third', 'fourth', 'fifth'):
                (source / 'code.py').write_text(revision)
                git('add', 'code.py')
                git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                    '-c', 'commit.gpgsign=false', 'commit', '-qm', revision)
            (source / 'code.py').write_text('staged')
            git('add', 'code.py')
            (source / 'code.py').write_text('unstaged on top')
            (source / 'new.py').write_text('untracked')
            with patch.object(sync_dsw, 'ROOT', source):
                snapshot = sync_dsw.build_git_snapshot(base)
            shutil.copytree(source, target, ignore=shutil.ignore_patterns('.git'))
            for name in ('data', 'logs'):
                shutil.rmtree(target / name)
                (target / name).symlink_to(source / name)
            snapshot.rename(target / '.git')
            self.assertEqual(sync_dsw.git_state(source), sync_dsw.git_state(target))
            count = subprocess.check_output(['git', '-C', str(target), 'rev-list', '--count', 'HEAD'], text=True)
            self.assertEqual(int(count), sync_dsw.GIT_HISTORY_DEPTH)
            with patch.object(_dsw_remote, 'TARGET', target):
                _dsw_remote.check_git_history(int(count))
                with self.assertRaisesRegex(RuntimeError, 'history mismatch'):
                    _dsw_remote.check_git_history(1)
            subprocess.run(['git', '-C', str(target), 'fsck', '--no-reflogs'], check=True)

    def test_short_history_uses_actual_snapshot_count(self):
        for revisions in (1, 2):
            with self.subTest(revisions=revisions), tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                source = base / 'source'
                subprocess.run(['git', 'init', '-q', str(source)], check=True)
                for revision in range(revisions):
                    (source / 'code.py').write_text(str(revision))
                    subprocess.run(['git', '-C', str(source), 'add', 'code.py'], check=True)
                    subprocess.run(['git', '-C', str(source), '-c', 'user.name=Test',
                                    '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false',
                                    'commit', '-qm', str(revision)], check=True)
                with patch.object(sync_dsw, 'ROOT', source):
                    snapshot = sync_dsw.build_git_snapshot(base)
                target = base / 'target'
                target.mkdir()
                snapshot.rename(target / '.git')
                with patch.object(_dsw_remote, 'TARGET', target):
                    _dsw_remote.check_git_history(revisions)


if __name__ == '__main__':
    unittest.main()
