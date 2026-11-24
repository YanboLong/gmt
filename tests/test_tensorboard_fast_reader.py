r"""用途：
Exercise Rust event-reader recovery through TensorBoard's real HTTP API.

Run with GMT_TB_TEST_BINARY=/path/to/patched/rustboard. No training or existing
TensorBoard process is touched; each test owns a temporary logdir and server.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    GMT_TB_TEST_BINARY="$PWD/dlc_scripts/_tensorboard_fast/rustboard" PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_tensorboard_fast_reader.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    failure：注入的损坏类型：头 CRC、载荷 CRC、非法 protobuf、残缺头或残缺载荷。由 pytest 自动枚举，不是 CLI 参数。
    remove_directory：删除整个 run 目录还是仅删除事件文件。由 pytest 自动枚举，不是 CLI 参数。
    append_to_restored：旧事件文件恢复后是否再追加数据。由 pytest 自动枚举，不是 CLI 参数。
    server：本用例独占的临时 TensorBoard HTTP/Rust 服务；无需命令行传入。
    GMT_TB_TEST_BINARY：已构建的 Rust 数据服务器可执行文件；未设置时跳过。
    需要允许本机 socket；使用临时端口，不连接生产 TensorBoard。
    条件跳过说明：set GMT_TB_TEST_BINARY to exercise a Rust TensorBoard data server。
    可选依赖缺失时跳过：tensorboard。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

pytest.importorskip("tensorboard")
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.compat.tensorflow_stub import pywrap_tensorflow


pytestmark = pytest.mark.skipif(
    not os.environ.get("GMT_TB_TEST_BINARY"),
    reason="set GMT_TB_TEST_BINARY to exercise a Rust TensorBoard data server",
)


def _record(payload: bytes) -> bytes:
    header = struct.pack("<Q", len(payload))
    crc = pywrap_tensorflow.masked_crc32c
    return header + struct.pack("<I", crc(header)) + payload + struct.pack("<I", crc(payload))


def _scalar(step: int) -> bytes:
    return _record(event_pb2.Event(
        wall_time=1_700_000_000 + step,
        step=step,
        summary=summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag="metric", simple_value=step)]),
    ).SerializeToString())


def _append(path: Path, content: bytes) -> None:
    with path.open("ab") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


class _TensorBoard:
    def __init__(self, root: Path, binary: Path):
        self.logdir = root / "logs"
        self.logdir.mkdir()
        self.output_path = root / "tensorboard.log"
        self.output = self.output_path.open("wb")
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.started = time.monotonic()
        env = dict(os.environ, TENSORBOARD_DATA_SERVER_BINARY=str(binary), RUST_LOG="warn")
        self.process = subprocess.Popen(
            [sys.executable, "-m", "tensorboard.main", "--logdir", str(self.logdir),
             "--host", "127.0.0.1", "--port", str(port), "--load_fast=true",
             "--reload_interval", "1", "--samples_per_plugin", "scalars=10000",
             "--extra_data_server_flags=--checksum"],
            cwd=root, env=env, stdout=self.output, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def close(self) -> None:
        # The Rust child is in this test-owned process group. Kill only that
        # group, including when TensorBoard exited before its child did.
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=5)
        self.output.close()

    def get(self, path: str):
        with urllib.request.urlopen(self.base + path, timeout=2) as response:
            return json.load(response)

    def wait(self, read, expected, *, timeout: float = 12):
        deadline = min(time.monotonic() + timeout, self.started + 50)
        last = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                pytest.fail(f"TensorBoard exited ({self.process.returncode}):\n{self.output_path.read_text()}")
            try:
                last = read()
                if last == expected:
                    return last
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = repr(exc)
            time.sleep(0.1)
        pytest.fail(f"Expected {expected!r}, last response {last!r}:\n{self.output_path.read_text()}")

    def event_file(self, run: str, content: bytes) -> Path:
        folder = self.logdir / run
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "events.out.tfevents.1700000000.test"
        path.write_bytes(content)
        return path

    def points(self, run: str):
        query = urllib.parse.urlencode({"run": run, "tag": "metric"})
        return [(entry[1], entry[2]) for entry in self.get("/data/plugin/scalars/scalars?" + query)]

    def wait_points(self, run: str, steps: list[int]):
        self.wait(lambda: self.points(run), [(step, float(step)) for step in steps])


@pytest.fixture
def server(tmp_path):
    binary = Path(os.environ["GMT_TB_TEST_BINARY"]).resolve()
    assert binary.is_file() and os.access(binary, os.X_OK), f"Not an executable: {binary}"
    service = _TensorBoard(tmp_path, binary)
    try:
        service.wait(
            lambda: "GrpcDataProvider" in service.get("/data/environment")["debug"]["data_provider"],
            True,
            timeout=20,
        )
        yield service
    finally:
        service.close()


@pytest.mark.parametrize("failure", ["header_crc", "payload_crc", "invalid_proto", "partial_header", "partial_payload"])
def test_fast_reader_retries_same_record_without_skipping_or_duplicates(server, failure):
    first = _scalar(0) + _scalar(1)
    second, third = _scalar(2), _scalar(3)
    damaged = bytearray(second)
    if failure == "header_crc":
        damaged[8] ^= 1
    elif failure == "payload_crc":
        damaged[-1] ^= 1
    elif failure == "invalid_proto":
        damaged = _record(b"\x80")
    elif failure == "partial_header":
        damaged = second[:7]
    else:
        damaged = second[:-3]
    # For complete bad records, a valid later record proves the reader does
    # not skip bad data to make its curve look current.
    bad_tail = bytes(damaged) + (third if failure in {"header_crc", "payload_crc", "invalid_proto"} else b"")
    path = server.event_file("broken", first + bad_tail)
    healthy = server.event_file("healthy", _scalar(0))
    server.wait_points("broken", [0, 1])
    for step in (1, 2):
        _append(healthy, _scalar(step))
        server.wait_points("healthy", list(range(step + 1)))
        assert server.points("broken") == [(0, 0.0), (1, 1.0)]

    # Repair the same inode in place. A cached bad header/payload and a stale
    # file offset must both be discarded; successful earlier records stay.
    with path.open("r+b") as stream:
        stream.seek(len(first))
        stream.write(second + third)
        stream.truncate()
        stream.flush()
        os.fsync(stream.fileno())
    server.wait_points("broken", [0, 1, 2, 3])
    _append(path, _scalar(4))
    server.wait_points("broken", [0, 1, 2, 3, 4])


@pytest.mark.parametrize("remove_directory", [False, True])
def test_fast_reader_missing_file_does_not_block_new_runs_or_restoration(server, remove_directory):
    old = server.event_file("old", _scalar(0))
    healthy = server.event_file("healthy", _scalar(0))
    server.wait_points("old", [0])
    if remove_directory:
        # Remove the complete run from discovery atomically. CPFS/NFS may keep
        # hidden placeholders for unlinked open files, making rmtree fail with
        # ENOTEMPTY before the behavior under test is reached. Keep the moved
        # directory outside logdir and restore it after discovery notices.
        parked = server.logdir.parent / "removed-old-run"
        old.parent.rename(parked)
    else:
        old.unlink()
    for step in (1, 2):
        _append(healthy, _scalar(step))
        server.wait_points("healthy", list(range(step + 1)))
    server.wait(lambda: "old" in server.get("/data/runs"), False)

    new = server.event_file("new", _scalar(7))
    server.wait_points("new", [7])
    _append(new, _scalar(8))
    server.wait_points("new", [7, 8])
    if remove_directory:
        parked.rename(old.parent)
        _append(old, _scalar(1))
    else:
        old = server.event_file("old", _scalar(0) + _scalar(1))
    server.wait_points("old", [0, 1])
    _append(old, _scalar(2))
    server.wait_points("old", [0, 1, 2])


@pytest.mark.parametrize("failure", ["header_crc", "partial_header"])
def test_fast_reader_preserves_chronology_across_files_in_one_run(server, failure):
    first, pending = _scalar(0), _scalar(1)
    damaged = bytearray(pending)
    if failure == "header_crc":
        damaged[8] ^= 1
    else:
        damaged = pending[:7]
    older = server.event_file("resumed", first + bytes(damaged))
    newer = older.with_name("events.out.tfevents.1700000001.test")
    newer.write_bytes(_scalar(2))
    healthy = server.event_file("healthy", _scalar(0))
    server.wait_points("resumed", [0])
    for step in (1, 2):
        _append(healthy, _scalar(step))
        server.wait_points("healthy", list(range(step + 1)))
        assert server.points("resumed") == [(0, 0.0)]

    # If step 2 from the newer file were consumed before repairing the older
    # file, replaying step 1 could trigger reservoir preemption and erase step
    # 2 permanently. Defer only newer files of this run, not healthy runs.
    with older.open("r+b") as stream:
        stream.seek(len(first))
        stream.write(pending)
        stream.truncate()
        stream.flush()
        os.fsync(stream.fileno())
    server.wait_points("resumed", [0, 1, 2])
    _append(newer, _scalar(3))
    server.wait_points("resumed", [0, 1, 2, 3])


@pytest.mark.parametrize("append_to_restored", [False, True])
def test_fast_reader_defers_newer_file_until_missing_older_file_returns(server, append_to_restored):
    older = server.event_file("resumed", _scalar(0))
    newer = older.with_name("events.out.tfevents.1700000001.test")
    # Keep the run discoverable throughout the removal: this tests recovery of
    # a missing file within an existing run, not deletion/recreation of a run.
    newer.write_bytes(b"")
    healthy = server.event_file("healthy", _scalar(0))
    server.wait_points("resumed", [0])
    older.unlink()
    _append(newer, _scalar(2))
    for step in (1, 2):
        _append(healthy, _scalar(step))
        server.wait_points("healthy", list(range(step + 1)))
        assert server.points("resumed") == [(0, 0.0)]

    older.write_bytes(_scalar(0) + (_scalar(1) if append_to_restored else b""))
    expected = [0, 1, 2] if append_to_restored else [0, 2]
    server.wait_points("resumed", expected)
    _append(newer, _scalar(3))
    server.wait_points("resumed", expected + [3])
