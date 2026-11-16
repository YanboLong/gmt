"""A temporary bad read must not permanently poison TensorBoard's cursor."""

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
