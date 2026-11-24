r"""用途：
A temporary bad read must not permanently poison TensorBoard's cursor.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_tensorboard_cpfs_reader.py

参数说明：
    caplog：pytest 捕获日志记录的 fixture，用于验证告警频率与恢复通知。
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    bad_tail：注入的损坏记录尾部：坏 CRC、残缺头或残缺载荷。由 pytest 自动枚举，不是 CLI 参数。
    remove_directory：删除整个 run 目录还是仅删除事件文件。由 pytest 自动枚举，不是 CLI 参数。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
    monkeypatch：pytest 提供的环境变量/函数替换，结束后自动还原；无需命令行传入。
"""

import importlib.util
import logging
from pathlib import Path
import struct

import pytest
from tensorboard.compat.tensorflow_stub import errors, pywrap_tensorflow


def load_launcher():
    path = Path(__file__).parents[1] / "dlc_scripts/tensorboard_cpfs.py"
    spec = importlib.util.spec_from_file_location("tensorboard_cpfs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(data):
    header = struct.pack("<Q", len(data))
    return (header + struct.pack("<I", pywrap_tensorflow.masked_crc32c(header))
            + data + struct.pack("<I", pywrap_tensorflow.masked_crc32c(data)))


def test_original_reader_retains_bad_bytes_even_after_file_is_valid(tmp_path):
    path = tmp_path / "events"
    first, second = record(b"first"), record(b"second")
    path.write_bytes(first + b"\0" * 12)
    reader = pywrap_tensorflow.PyRecordReader_New(str(path))
    reader.GetNext()
    with pytest.raises(errors.DataLossError):
        reader.GetNext()
    path.write_bytes(first + second)
    # Regression reproduced: still fails, although a fresh read succeeds.
    with pytest.raises(errors.DataLossError):
        reader.GetNext()
    fresh = pywrap_tensorflow.PyRecordReader_New(str(path))
    fresh.GetNext()
    fresh.GetNext()
    assert fresh.record() == b"second"


@pytest.mark.parametrize("bad_tail", [b"\0" * 12, record(b"second")[:10], record(b"second")[:-2]])
def test_reopens_at_last_valid_record_without_duplicates_or_skips(tmp_path, bad_tail):
    module = load_launcher()
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        first, second = record(b"first"), record(b"second")
        path.write_bytes(first + bad_tail)
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        reader.GetNext()
        assert reader.record() == b"first"
        with pytest.raises(errors.DataLossError):
            reader.GetNext()
        path.write_bytes(first + second)
        reader.GetNext()
        assert reader.record() == b"second"
        with pytest.raises(errors.OutOfRangeError):
            reader.GetNext()
        with path.open("ab") as stream:
            stream.write(record(b"third"))
        reader.GetNext()
        assert reader.record() == b"third"
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_permanently_corrupt_record_is_never_skipped(tmp_path):
    module = load_launcher()
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        path.write_bytes(record(b"first") + b"\0" * 12 + record(b"later"))
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        reader.GetNext()
        for _ in range(3):
            with pytest.raises(errors.DataLossError):
                reader.GetNext()
            assert reader._committed_offset == len(record(b"first"))
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_transient_failures_do_not_warn(tmp_path, monkeypatch, caplog):
    module = load_launcher()
    now = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    caplog.set_level(logging.WARNING, logger="tensorboard")
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        path.write_bytes(b"\0" * 12)
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        for instant in [0, 5, 59]:
            now[0] = instant
            with pytest.raises(errors.DataLossError):
                reader.GetNext()
        path.write_bytes(record(b"recovered"))
        reader.GetNext()
        assert reader.record() == b"recovered"
        assert not caplog.records
        assert reader._failure_since is None
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_persistent_failure_warns_periodically_and_reports_recovery(tmp_path, monkeypatch, caplog):
    module = load_launcher()
    now = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    caplog.set_level(logging.WARNING, logger="tensorboard")
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        path.write_bytes(b"\0" * 12)
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        for instant, expected_warnings in [(0, 0), (59, 0), (60, 1), (65, 1), (359, 1), (360, 2)]:
            now[0] = instant
            with pytest.raises(errors.DataLossError):
                reader.GetNext()
            assert len(caplog.records) == expected_warnings
            assert reader._committed_offset == 0
        path.write_bytes(record(b"recovered"))
        now[0] = 365
        reader.GetNext()
        assert reader.record() == b"recovered"
        assert "Recovered after 365s" in caplog.messages[-1]
        assert reader._failure_since is None
        with path.open("ab") as stream:
            stream.write(b"\0" * 12)
        now[0] = 366
        with pytest.raises(errors.DataLossError):
            reader.GetNext()
        assert len(caplog.records) == 3
        assert reader._failure_since == 366
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_eof_after_failed_record_does_not_clear_stall_timer(tmp_path, monkeypatch, caplog):
    module = load_launcher()
    now = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    caplog.set_level(logging.WARNING, logger="tensorboard")
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        path.write_bytes(b"\0" * 12)
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        with pytest.raises(errors.DataLossError):
            reader.GetNext()
        path.write_bytes(b"")
        now[0] = 61
        with pytest.raises(errors.OutOfRangeError):
            reader.GetNext()
        assert len(caplog.records) == 1
        assert "No progress for 61s at byte 0" in caplog.messages[0]
        assert reader._failure_since == 0
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_missing_file_on_first_open_is_retryable(tmp_path):
    from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader

    module = load_launcher()
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        loader = RawEventFileLoader(str(path))
        assert list(loader.Load()) == []
        assert list(loader.Load()) == []
        path.write_bytes(record(b"first"))
        assert list(loader.Load()) == [b"first"]
        assert list(loader.Load()) == []
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_missing_file_after_eof_recovers_without_duplicate_or_closed_handle(tmp_path):
    module = load_launcher()
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        first, second = record(b"first"), record(b"second")
        path.write_bytes(first)
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        reader.GetNext()
        with pytest.raises(errors.OutOfRangeError):
            reader.GetNext()
        previous_handle = reader.file_handle
        path.unlink()
        for _ in range(3):
            with pytest.raises(errors.DataLossError, match="will retry"):
                reader.GetNext()
            assert reader._committed_offset == len(first)
            assert not previous_handle.closed
        path.write_bytes(first + second)
        reader.GetNext()
        assert reader.record() == b"second"
        assert previous_handle.closed
        assert reader._committed_offset == len(first + second)
        with pytest.raises(errors.OutOfRangeError):
            reader.GetNext()
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_oserror_mid_record_retries_from_last_validated_offset(tmp_path):
    module = load_launcher()
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        first, second = record(b"first"), record(b"second")
        path.write_bytes(first + second)
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        reader.GetNext()

        class FailingRead:
            def __init__(self, handle):
                self.handle = handle
                self.calls = 0

            def read(self, size):
                data = self.handle.read(size)
                self.calls += 1
                if self.calls == 3:
                    raise OSError("temporary shared-filesystem read failure")
                return data

            def __getattr__(self, name):
                return getattr(self.handle, name)

        reader.file_handle = FailingRead(reader.file_handle)
        with pytest.raises(errors.DataLossError, match="temporary shared-filesystem"):
            reader.GetNext()
        assert reader._committed_offset == len(first)
        reader.GetNext()
        assert reader.record() == b"second"
        assert reader._committed_offset == len(first + second)
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


def test_unavailable_file_warns_periodically_and_reports_recovery(tmp_path, monkeypatch, caplog):
    module = load_launcher()
    now = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    caplog.set_level(logging.WARNING, logger="tensorboard")
    original = module.install_reader_patch()
    try:
        path = tmp_path / "events"
        reader = pywrap_tensorflow.PyRecordReader_New(str(path))
        for instant, expected in [(0, 0), (59, 0), (60, 1), (65, 1), (359, 1), (360, 2)]:
            now[0] = instant
            with pytest.raises(errors.DataLossError):
                reader.GetNext()
            assert len(caplog.records) == expected
        path.write_bytes(record(b"recovered"))
        now[0] = 365
        reader.GetNext()
        assert reader.record() == b"recovered"
        assert "Recovered after 365s" in caplog.messages[-1]
    finally:
        pywrap_tensorflow.PyRecordReader_New = original


@pytest.mark.parametrize("remove_directory", [False, True])
def test_multiplexer_keeps_discovering_and_reloading_after_file_disappears(tmp_path, remove_directory):
    from tensorboard.backend.event_processing import plugin_event_multiplexer
    from tensorboard.compat.proto import event_pb2, summary_pb2

    def scalar_record(step):
        event = event_pb2.Event(
            wall_time=100 + step, step=step,
            summary=summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag="metric", simple_value=step)]),
        )
        return record(event.SerializeToString())

    module = load_launcher()
    original = module.install_reader_patch()
    try:
        logdir = tmp_path / "logs"
        logdir.mkdir()
        old_dir = logdir / "old_run"
        old_dir.mkdir()
        old_file = old_dir / "events.out.tfevents.1"
        old_file.write_bytes(scalar_record(1))
        multiplexer = plugin_event_multiplexer.EventMultiplexer()
        multiplexer.AddRunsFromDirectory(str(logdir)).Reload()
        assert [event.step for event in multiplexer.Tensors("old_run", "metric")] == [1]

        if remove_directory:
            # Move the run outside the watched root. On CPFS/NFS, unlinking
            # an open event file can leave a hidden placeholder and make
            # rmtree fail before the reader's missing-directory path is tested.
            old_dir.rename(tmp_path / "removed-old-run")
        else:
            old_file.unlink()
        # Reproduce repeated polls of the unavailable old file before the new
        # run exists. Previously the second poll raised "read of closed file".
        multiplexer.AddRunsFromDirectory(str(logdir)).Reload()
        multiplexer.AddRunsFromDirectory(str(logdir)).Reload()
        new_dir = logdir / "new_run"
        new_dir.mkdir()
        new_file = new_dir / "events.out.tfevents.2"
        new_file.write_bytes(scalar_record(2))
        multiplexer.AddRunsFromDirectory(str(logdir)).Reload()
        with new_file.open("ab") as stream:
            stream.write(scalar_record(3))
        multiplexer.AddRunsFromDirectory(str(logdir)).Reload()
        assert [event.step for event in multiplexer.Tensors("new_run", "metric")] == [2, 3]
        if remove_directory:
            assert "old_run" not in multiplexer.Runs()
        else:
            old_file.write_bytes(scalar_record(1) + scalar_record(4))
            multiplexer.AddRunsFromDirectory(str(logdir)).Reload()
            assert [event.step for event in multiplexer.Tensors("old_run", "metric")] == [1, 4]
    finally:
        pywrap_tensorflow.PyRecordReader_New = original
