#!/usr/bin/env bash
# The local checkout is authoritative; deploy code only to the private 580 copy.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$script_dir/sync_dsw.py" "$@"
