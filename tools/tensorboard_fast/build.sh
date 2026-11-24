#!/usr/bin/env bash
# Build an isolated TensorBoard data server; never modify the training env.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
UPSTREAM_URL=https://github.com/tensorflow/tensorboard.git
UPSTREAM_COMMIT=7b57f56cb3f2075a41e9b886b902679eb39fa1a4
PATCH_FILE="$SCRIPT_DIR/retry.patch"
GMT_RUST_CARGO="${GMT_RUST_CARGO:-cargo}"
GMT_RUST_BUILD_JOBS="${GMT_RUST_BUILD_JOBS:-4}"
GMT_RUST_OUTPUT_DIR="${GMT_RUST_OUTPUT_DIR:-$REPO_DIR/dlc_scripts/_tensorboard_fast}"
# Preserve the upstream lockfile, whose old time crate does not compile with
# Rust >= 1.80. This selects a toolchain for rustup proxies without changing the
# user's global default. A direct Cargo binary must use a matching compiler.
export RUSTUP_TOOLCHAIN="${GMT_RUST_TOOLCHAIN:-${RUSTUP_TOOLCHAIN:-1.79.0}}"

if [[ ! "$GMT_RUST_BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "GMT_RUST_BUILD_JOBS must be a positive integer" >&2
  exit 2
fi
test -s "$PATCH_FILE" || { echo "Missing Rust retry patch: $PATCH_FILE" >&2; exit 1; }
command -v "$GMT_RUST_CARGO" >/dev/null || { echo "Cargo not found: $GMT_RUST_CARGO" >&2; exit 1; }
command -v git >/dev/null
command -v python3 >/dev/null

build_dir="$(mktemp -d "${GMT_RUST_BUILD_ROOT:-${TMPDIR:-/tmp}}/gmt-tensorboard-build.XXXXXXXX")"
trap 'rm -rf -- "$build_dir"' EXIT
source_dir="$build_dir/source"
git init -q "$source_dir"
git -C "$source_dir" remote add origin "$UPSTREAM_URL"
git -C "$source_dir" fetch --quiet --depth=1 origin "$UPSTREAM_COMMIT"
git -C "$source_dir" checkout --quiet --detach FETCH_HEAD
test "$(git -C "$source_dir" rev-parse HEAD)" = "$UPSTREAM_COMMIT"
git -C "$source_dir" apply --check "$PATCH_FILE"
git -C "$source_dir" apply "$PATCH_FILE"

manifest_path="$source_dir/tensorboard/data/server/Cargo.toml"
# --locked prevents dependency drift. Use an external CARGO_TARGET_DIR when
# repeated builds should reuse the compilation cache.
"$GMT_RUST_CARGO" test --locked --manifest-path "$manifest_path" \
  --jobs "$GMT_RUST_BUILD_JOBS" --lib
"$GMT_RUST_CARGO" build --locked --manifest-path "$manifest_path" \
  --jobs "$GMT_RUST_BUILD_JOBS" --release --bin rustboard

# Cargo metadata resolves an optional external CARGO_TARGET_DIR correctly.
target_dir="$("$GMT_RUST_CARGO" metadata --locked --no-deps --format-version 1 \
  --manifest-path "$manifest_path" | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"
binary="$target_dir/release/rustboard"
test -x "$binary"
"$binary" --version
mkdir -p "$GMT_RUST_OUTPUT_DIR"

python3 - "$binary" "$GMT_RUST_OUTPUT_DIR" "$UPSTREAM_COMMIT" "$PATCH_FILE" "$GMT_RUST_CARGO" "$source_dir" <<'PY'
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

binary, destination, commit, patch, cargo, source = sys.argv[1:]
binary, destination, patch, source = map(Path, (binary, destination, patch, source))
data = binary.read_bytes()
compiler = os.environ.get("RUSTC")
if not compiler:
    sibling = Path(shutil.which(cargo)).parent / "rustc"
    compiler = str(sibling) if sibling.is_file() else "rustc"
manifest = {
    "upstream_url": "https://github.com/tensorflow/tensorboard.git",
    "upstream_commit": commit,
    "upstream_tag": "2.21.0",
    "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
    "binary_sha256": hashlib.sha256(data).hexdigest(),
    "cargo_lock_sha256": hashlib.sha256((source / "tensorboard/data/server/Cargo.lock").read_bytes()).hexdigest(),
    "cargo_version": subprocess.check_output([cargo, "--version"], text=True).strip(),
    "rustc_version": subprocess.check_output([compiler, "-vV"], text=True).strip(),
    "binary_version": subprocess.check_output([str(binary), "--version"], text=True).strip(),
    "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "verification": "cargo test --locked --lib",
}
for name, payload, mode in (
    ("rustboard", data, 0o755),
    ("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode(), 0o644),
):
    with tempfile.NamedTemporaryFile(dir=destination, prefix="." + name + ".", delete=False) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    temporary.chmod(mode)
    os.replace(temporary, destination / name)
print("Installed isolated Rust data server:", destination / "rustboard")
print("Build manifest:", destination / "manifest.json")
PY
