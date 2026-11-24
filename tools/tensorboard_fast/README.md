# TensorBoard Rust reader with retry

This builds a separate Rust data-server executable for the 580 TensorBoard
service. It does not install packages into the shared Python environment or
change a training process.

The source is TensorBoard `2.21.0`, commit
`7b57f56cb3f2075a41e9b886b902679eb39fa1a4`. Its Cargo package version is
`0.8.0-alpha.0`; the Python package may normally bundle `0.7.2`. Compatibility is
checked through the actual TensorBoard HTTP/gRPC interface, rather than assumed
from these version strings.

`retry.patch` changes the Rust reader's handling of temporary read failures.
It retains the last validated record boundary and retries from that position
with a fresh file reader. It must not skip corrupt records, repeatedly ingest
already accepted records, or prevent other runs from loading. The launcher
enables payload CRC checking as well as the always-checked length CRC.

Records remain ordered within each run. An unresolved earlier event file
(corrupt, incomplete, or temporarily missing) holds newer files in that same
run until it recovers. This prevents later checkpoint/resume metadata from
causing older records to be discarded during recovery. Other runs continue to
load. Removing a whole run removes it normally; intentionally deleting one old
file from an active, multi-file run may require restarting TensorBoard to accept
the new file set.

## Build

Build on a Linux system compatible with the destination's libc, preferably 580
itself. Required tools are Git, a Rust toolchain with its `rustfmt` component,
a C toolchain, and Python 3. The `tonic-reflection` build script invokes
`rustfmt`, including when using the minimal Rust profile. For a rustup toolchain,
install that component with `rustup component add rustfmt --toolchain 1.79.0`.
The build fetches the exact upstream commit, applies the maintained patch, runs
the Rust library tests, and builds only the `rustboard` executable with locked
dependencies. The validated toolchain is Rust **1.79.0**: the unchanged upstream
lockfile contains an old `time` crate that does not build with Rust 1.80 or later.
The script selects the toolchain through `RUSTUP_TOOLCHAIN` for this process; it
does not install a toolchain or change the user's global default.

```bash
bash tools/tensorboard_fast/build.sh
```

The default output directory is `dlc_scripts/_tensorboard_fast/`, which is ignored
by Git. It contains `rustboard` and `manifest.json`. The manifest records the
upstream commit, patch, Cargo.lock and binary SHA-256 hashes, toolchain version,
and build time.

Build options:

- `GMT_RUST_CARGO`: path to the `cargo` executable; defaults to `cargo` on `PATH`.
- `GMT_RUST_TOOLCHAIN`: Rust toolchain selected for rustup proxies; defaults to
  the existing `RUSTUP_TOOLCHAIN` or `1.79.0`. If using a direct Cargo binary,
  supply its matching compiler through `PATH` or `RUSTC`.
- `GMT_RUST_BUILD_JOBS`: maximum concurrent compilation jobs; defaults to `4`.
- `GMT_RUST_BUILD_ROOT`: existing directory for the temporary checkout; defaults
  to `TMPDIR` or `/tmp`. The checkout is removed on exit.
- `GMT_RUST_OUTPUT_DIR`: directory receiving the tested executable and manifest.
- `CARGO_TARGET_DIR`: optional external compilation cache, retained after build.

## End-to-end verification

Use a Python environment containing TensorBoard 2.21.0 and pytest. No training
or production monitoring process is used by these tests:

```bash
GMT_TB_TEST_BINARY="$PWD/dlc_scripts/_tensorboard_fast/rustboard" \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q tests/test_tensorboard_fast_reader.py
```

The integration tests use temporary logs and an independent HTTP port. They
verify the gRPC fast backend, recovery after corrupted or incomplete records,
missing-file recovery, discovery of new runs, and progress of healthy peer runs.

## Run on 580

```bash
bash /mnt/workspace/yanbo/src/gmt/dlc_scripts/tensorboard_580.sh
```

The service remains on `127.0.0.1:6007`; the existing local port-forward to
`16010` continues to work. `GMT_TB_DATA_SERVER_BINARY` overrides the patched
executable's location. The launcher refuses to start if that executable is
missing; it does not silently use the unpatched bundled server.
`GMT_TB_RELOAD_THREADS` defaults to `4` and must be a positive integer. It sets
`RAYON_NUM_THREADS` only for this monitoring process, limiting parallel Rust
reload work without changing the training processes. The Python fallback does
not modify this setting.

Inspect `/data/environment`: `debug.data_provider` should contain
`GrpcDataProvider`, and `debug.flags.load_fast` should be `true`.

For an explicit rollback to the Python retry reader:

```bash
GMT_TB_LOAD_FAST=false \
  bash /mnt/workspace/yanbo/src/gmt/dlc_scripts/tensorboard_580.sh
```

Restart only the monitoring service when changing its reader. Keep DLC training
and event files untouched. Changes to a checkpoint or motion pool are unrelated
to this service and are not required.
