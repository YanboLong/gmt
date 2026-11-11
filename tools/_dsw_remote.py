"""Remote deployment lease, sent by sync_dsw.py; standard library only."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

PRIVATE = Path('/opt/yanbo')
TARGET = PRIVATE / 'gmt'
SHARED = Path('/mnt/workspace/yanbo/src/gmt')
MARKER = TARGET / '.dsw-runtime.json'
LOCK = PRIVATE / '.gmt-sync.lock'
GIT_HISTORY_DEPTH = 3


def git_state(root):
    """Read provenance without changing .git/index on either computer."""
    def git(*args):
        return subprocess.check_output(
            ['git', '-C', str(root), *args], text=True,
            env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'},
        ).strip()

    return {
        'commit': git('rev-parse', 'HEAD'),
        'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
        'status': git('status', '--porcelain=v1', '--untracked-files=all'),
    }


def check_git_history(expected_count):
    count = subprocess.check_output(['git', '-C', str(TARGET), 'rev-list', '--count', 'HEAD'], text=True).strip()
    if type(expected_count) is not int or expected_count < 1 or int(count) != expected_count:
        raise RuntimeError(f'Runtime Git history mismatch: expected {expected_count} commits, found {count}.')
    subprocess.run(['git', '-C', str(TARGET), 'fsck', '--no-reflogs', '--no-dangling'], check=True,
                   stdout=sys.stderr)


def check_links():
    for name in ('data', 'logs'):
        link = TARGET / name
        if not link.is_symlink() or os.readlink(link) != str(SHARED / name):
            raise RuntimeError(f'Invalid runtime {name} link: {link}')


def check_storage():
    if not os.path.ismount('/mnt/workspace'):
        raise RuntimeError('CPFS /mnt/workspace is not mounted; refusing local fallback storage.')
    for name in ('data', 'logs'):
        if not (SHARED / name).is_dir():
            raise RuntimeError(f'Missing shared {name}: {SHARED / name}')


def check_idle():
    jobs = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            cwd = os.readlink(proc / 'cwd')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(a.endswith('/train.py') or a == 'train.py' for a in args):
            if cwd in (str(TARGET), str(SHARED)) or any('/gmt/' in a for a in args):
                jobs.append(proc.name)
    if jobs:
        raise RuntimeError(f'GMT training is running (PIDs {", ".join(jobs)}). Stop it before syncing code.')


def write_marker(config):
    temporary = MARKER.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(MARKER)


def main():
    mode = sys.argv[1]
    check_storage()
    if TARGET.is_symlink():
        raise RuntimeError(f'Refusing a symlink deployment root: {TARGET}')
    if mode != '--apply':
        state = {'exists': TARGET.is_dir()}
        if mode == '--verify' and state['exists']:
            config = json.loads(MARKER.read_text()) if MARKER.is_file() else {}
            if not config.get('ready'):
                raise RuntimeError('Runtime is incomplete. Run --apply first.')
            check_links()
            check_git_history(config.get('git_commit_count', config.get('git_depth')))
            state['git'] = git_state(TARGET)
        print(json.dumps(state), flush=True)
        return
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    PRIVATE.chmod(0o700)
    with LOCK.open('a') as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Training or another sync holds the deployment lock.') from None
        check_idle()
        TARGET.mkdir(mode=0o700, exist_ok=True)
        if os.path.lexists(TARGET / '.git') and (
            (TARGET / '.git').is_symlink() or not (TARGET / '.git').is_dir()
        ):
            raise RuntimeError('The runtime requires a private, standalone .git directory.')
        for name in ('data', 'logs'):
            link = TARGET / name
            if os.path.lexists(link) and (not link.is_symlink() or os.readlink(link) != str(SHARED / name)):
                raise RuntimeError(f'Refusing to replace unexpected data/log destination: {link}')
        config = {
            'ready': False, 'lock_path': str(LOCK), 'shared_mount': '/mnt/workspace',
            'data_dir': str(SHARED / 'data'), 'logs_dir': str(SHARED / 'logs'),
        }
        write_marker(config)
        for name in ('data', 'logs'):
            link = TARGET / name
            if not link.is_symlink():
                link.symlink_to(SHARED / name, target_is_directory=True)
        print(json.dumps({'exists': True, 'lease': 'exclusive'}), flush=True)
        # Hold the lock across transfer and verification. Interrupted deployments
        # remain disabled until the next successful sync.
        completion = sys.stdin.readline()
        if not completion:
            raise RuntimeError('Sync interrupted; runtime remains disabled until a successful --apply.')
        metadata = json.loads(completion)
        if metadata.get('verified') is not True:
            raise RuntimeError('Missing successful checksum verification.')
        check_storage()
        check_links()
        if git_state(TARGET) != metadata.get('git'):
            raise RuntimeError('Git commit, branch or working tree differ from the local repository.')
        check_git_history(metadata.get('git_commit_count'))
        config.update(metadata)
        config['ready'] = True
        write_marker(config)
        print('Deployment ready; data and checkpoints remain on CPFS.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'error': str(error)}), flush=True)
        sys.exit(1)
