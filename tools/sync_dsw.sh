#!/usr/bin/env bash
# Both DSW instances mount the same CPFS directory. This updates BOTH instances.
# Use system rsync on dsw-580; dsw-570 need not be online.
set -euo pipefail

mode="${1:---dry-run}"
if [[ "$#" -gt 1 || ( "$mode" != "--dry-run" && "$mode" != "--apply" && "$mode" != "--verify" ) ]]; then
    printf 'Usage: bash tools/sync_dsw.sh [--dry-run|--apply|--verify]\n' >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source_dir="$(cd -- "$script_dir/.." && pwd)"
destination='dsw-580:/mnt/workspace/yanbo/src/gmt/'
backup_dir="/mnt/workspace/yanbo/backups/gmt-sync-$(date +%Y%m%d-%H%M%S)-$$"
rsync_args=(
    -azc --no-owner --no-group --omit-dir-times
    --delete-delay --itemize-changes --stats
    --filter='H __pycache__/' --filter='H *.pyc' --filter='H *.pyo'
    "--exclude-from=$script_dir/dsw-sync.exclude"
    -e 'ssh -T -o BatchMode=yes -o ConnectTimeout=15'
)

printf 'Source: %s/\nDestination (shared by 570 and 580): %s\n' "$source_dir" "$destination"
if [[ "$mode" == '--apply' ]]; then
    printf 'Backups of overwritten/deleted files: %s\n' "$backup_dir"
    rsync_args+=(--backup "--backup-dir=$backup_dir" --info=progress2)
else
    rsync_args+=(--dry-run)
fi

if [[ "$mode" == '--verify' ]]; then
    report="$(mktemp)"
    trap 'rm -f -- "$report"' EXIT
    rsync "${rsync_args[@]}" "$source_dir/" "$destination" > "$report"
    cat -- "$report"
    if grep -Eq '^(\*deleting|[<>ch.][fdLDS])' "$report"; then
        printf 'Verification failed: differences remain.\n' >&2
        exit 1
    fi
    printf 'Verified: all included files match by checksum.\n'
else
    rsync "${rsync_args[@]}" "$source_dir/" "$destination"
fi
