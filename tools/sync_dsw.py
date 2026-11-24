"""Deploy local GMT code and current Git commit to dsw-580; keep data and logs on CPFS."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from _dsw_remote import GIT_HISTORY_DEPTH, git_state

ROOT = Path(__file__).resolve().parents[1]
HOST = 'dsw-580'
DESTINATION = '/opt/yanbo/gmt/'
SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
       '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3']


def tracked_includes():
    """Keep tracked artifacts too, so excluded directories do not create fake deletions."""
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    includes = set()
    for name in filter(None, paths):
        path = Path(name)
        if path.parts[0] in ('data', 'logs'):
            raise RuntimeError(f'Tracked file conflicts with CPFS link: {name}')
        for item in (path, *path.parents):
            if item == Path('.'):
                continue
            # Rsync includes are patterns; escape literal pattern metacharacters.
            literal = str(item).replace('\\', '\\\\')
            for char in '*?[':
                literal = literal.replace(char, '\\' + char)
            includes.add('/' + literal + ('/' if item != path else ''))
    return '\n'.join(sorted(includes)) + '\n'


def build_git_snapshot(directory):
    """Bounded shallow history plus the index preserves staged/unstaged state."""
    snapshot = Path(directory) / 'git'
    subprocess.run(['git', 'clone', '--bare', f'--depth={GIT_HISTORY_DEPTH}', '--single-branch', '--no-tags',
                    '--quiet', ROOT.as_uri(), str(snapshot)], check=True)
    subprocess.run(['git', '--git-dir', str(snapshot), 'config', 'core.bare', 'false'], check=True)
    shutil.copy2(ROOT / '.git/index', snapshot / 'index')
    # The index may reference staged blobs that are not reachable from HEAD.
    entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=ROOT).split(b'\0')
    objects = sorted({entry.split()[1] for entry in entries if entry and not entry.startswith(b'160000 ')})
    check = subprocess.check_output(
        ['git', '--git-dir', str(snapshot), 'cat-file', '--batch-check'],
        input=b'\n'.join(objects) + b'\n',
    )
    missing = [line.split()[0] for line in check.splitlines() if line.endswith(b' missing')]
    if missing:
        with tempfile.TemporaryFile() as pack:
            subprocess.run(['git', 'pack-objects', '--stdout'], cwd=ROOT,
                           input=b'\n'.join(missing) + b'\n', stdout=pack, check=True)
            pack.seek(0)
            subprocess.run(['git', '--git-dir', str(snapshot), 'index-pack', '--stdin'],
                           stdin=pack, stdout=subprocess.DEVNULL, check=True)
    if (ROOT / '.git/info/exclude').exists():
        shutil.copy2(ROOT / '.git/info/exclude', snapshot / 'info/exclude')
    return snapshot


def rsync_args(destination, includes, *, git_snapshot=None, dry_run=False):
    args = [
        'rsync', '-azc', '--no-owner', '--no-group', '--omit-dir-times',
        '--delete-delay', '--itemize-changes', '--out-format=%i %n%L',
        '-e', shlex.join(SSH),
    ]
    if git_snapshot is not None:
        source = git_snapshot
        destination += '.git/'
        # Git LFS may populate its local cache during read-only status checks.
        args += ['--exclude=/lfs/']
    else:
        source = ROOT
        args += [f'--include-from={includes}', '--filter=H /tmp/***', '--filter=R /tmp/***',
                 f'--exclude-from={ROOT / "tools/dsw-sync.exclude"}']
    if dry_run:
        args.append('--dry-run')
    return [*args, f'{source}/', f'{HOST}:{destination}']


def verify(includes, destination=DESTINATION):
    result = subprocess.run(rsync_args(destination, includes, dry_run=True),
                            text=True, capture_output=True, check=True)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end='')
    if result.stdout.strip():
        print(result.stdout, end='')
        raise RuntimeError('Verification failed: differences remain. Finish local edits/Git operations, then --apply.')
    print('Verified: included working-tree files match by checksum.', flush=True)


def run(mode, includes, git_snapshot, destination=DESTINATION):
    # Count the actual snapshot: short repositories and merge histories need
    # not have exactly `depth` reachable commits.
    snapshot_count = None if git_snapshot is None else int(subprocess.check_output(
        ['git', '--git-dir', str(git_snapshot), 'rev-list', '--count', 'HEAD'], text=True,
    ).strip())
    helper = (ROOT / 'tools/_dsw_remote.py').read_text()
    command = shlex.join(['python3', '-u', '-c', helper, mode, destination])
    with subprocess.Popen([*SSH, HOST, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as remote:
        try:
            line = remote.stdout.readline()
            if not line:
                raise RuntimeError('Remote preflight failed before returning a status.')
            state = json.loads(line)
            if 'error' in state:
                raise RuntimeError(state['error'])
            if mode == '--apply':
                for snapshot in (None, git_snapshot):
                    subprocess.run(rsync_args(destination, includes, git_snapshot=snapshot), check=True)
                verify(includes, destination)
                provenance = git_state(ROOT)
                remote.stdin.write(json.dumps({
                    'verified': True, 'source_commit': provenance['commit'], 'git': provenance,
                    'git_depth': GIT_HISTORY_DEPTH, 'git_commit_count': snapshot_count,
                    'verified_at': datetime.now(timezone.utc).isoformat(),
                }) + '\n')
                remote.stdin.flush()
            elif mode == '--verify':
                if not state['exists']:
                    raise RuntimeError('Runtime does not exist yet. Run --apply first.')
                verify(includes, destination)
                if state['git'] != git_state(ROOT):
                    raise RuntimeError('Git commit, branch or working tree differ from the local repository.')
                print('Verified: current commit, branch, working tree and recorded snapshot history match.', flush=True)
            else:
                for snapshot in (None, git_snapshot):
                    # Preview under an existing parent, without creating it.
                    parent = state.get('preview_parent', '/opt').rstrip('/')
                    preview = destination if state['exists'] else f'{parent}/.gmt-preview-{os.getpid()}/'
                    if snapshot is not None and not state['exists']:
                        preview = parent + '/'  # The .git target is only used for a dry run.
                    command = rsync_args(preview, includes, git_snapshot=snapshot, dry_run=True)
                    subprocess.run(command[:-2] + ['--stats'] + command[-2:], check=True)
            remote.stdin.close()
            tail = remote.stdout.read()
            if tail:
                print(tail, end='')
            if remote.wait() != 0:
                raise RuntimeError('Remote deployment did not finish successfully.')
        finally:
            if not remote.stdin.closed:
                remote.stdin.close()
            remote.wait()  # EOF releases the remote lease on failure too.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', default=DESTINATION,
                        help='Code deployment directory on 580; default /opt/yanbo/gmt. '
                             'Shared DLC copies may use /mnt/workspace/yanbo/src/gmt/test_32_gpu/<name>.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--apply', action='store_true', help='Sync and verify (default); refuses active GMT training.')
    group.add_argument('--dry-run', action='store_true', help='Preview without modifying the server.')
    group.add_argument('--verify', action='store_true', help='Verify content and Git state without modifying the server.')
    args = parser.parse_args()
    from _dsw_remote import validate_destination
    destination = str(validate_destination(args.destination)) + '/'
    mode = '--dry-run' if args.dry_run else '--verify' if args.verify else '--apply'
    if not (ROOT / '.git').is_dir() or (ROOT / '.git').is_symlink():
        raise RuntimeError('Deploy from the main local checkout with a standalone .git directory, not a linked worktree.')
    git_dir = ROOT / '.git'
    locks = list(git_dir.glob('*.lock'))
    for name in ('refs', 'objects'):
        locks.extend((git_dir / name).rglob('*.lock'))
    if locks:
        raise RuntimeError('A local Git lock exists. Finish Git operations before syncing.')
    print(f'Source: {ROOT}/\nRuntime: {HOST}:{destination}', flush=True)
    print(f'Syncing code and current commit (depth={GIT_HISTORY_DEPTH}). Local history stays complete; data/logs stay on CPFS.', flush=True)
    with tempfile.TemporaryDirectory(prefix='gmt-sync-') as temporary:
        includes = Path(temporary) / 'includes.txt'
        includes.write_text(tracked_includes())
        snapshot = None if mode == '--verify' else build_git_snapshot(temporary)
        run(mode, str(includes), snapshot, destination)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError, OSError, ValueError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
