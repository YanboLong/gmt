"""TensorBoard launcher with retryable reads of concurrently growing CPFS logs.

The TensorFlow-free reader retains failed record bytes indefinitely. A transient
checksum failure can therefore pin a run even after a fresh reader sees valid
data. Reopen local files at the last validated record on EOF/data loss; never
skip bytes, alter source logs, or patch the shared Python installation.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import time


STALL_WARNING_SECONDS = 60.0
STALL_REPEAT_SECONDS = 300.0


def install_reader_patch():
    from tensorboard.compat.tensorflow_stub import errors, pywrap_tensorflow

    original = pywrap_tensorflow.PyRecordReader_New

    class ReopeningRecordReader(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._committed_offset = 0
            self._failure_since = None
            self._last_warning_time = None
            self._failure_detail = None
            self._reopen()

        def _reopen(self):
            self.file_handle.close()
            # Native local reads avoid GFile's separate read-ahead cache.
            self.file_handle = open(self.filename, "rb")
            self.file_handle.seek(self._committed_offset)
            self._buffer = b""
            self._buffer_pos = 0

        def GetNext(self):
            try:
                super().GetNext()
            except (errors.DataLossError, errors.OutOfRangeError) as exc:
                now = time.monotonic()
                if isinstance(exc, errors.DataLossError):
                    if self._failure_since is None:
                        self._failure_since = now
                    self._failure_detail = str(exc)
                # A growing shared file can expose an incomplete record briefly.
                # Alert only if the SAME record remains unreadable, including
                # retries that see EOF after an earlier checksum failure.
                if self._failure_since is not None:
                    stalled_for = now - self._failure_since
                    warning_due = (self._last_warning_time is None
                                   or now - self._last_warning_time >= STALL_REPEAT_SECONDS)
                    if stalled_for >= STALL_WARNING_SECONDS and warning_due:
                        logging.getLogger("tensorboard").warning(
                            "[CPFS reader] No progress for %.0fs at byte %d of %s; "
                            "still reopening and retrying without skipping data: %s",
                            stalled_for, self._committed_offset,
                            os.fsdecode(self.filename), self._failure_detail,
                        )
                        self._last_warning_time = now
                self._reopen()
                raise
            else:
                if self._last_warning_time is not None:
                    logging.getLogger("tensorboard").warning(
                        "[CPFS reader] Recovered after %.0fs at byte %d of %s; "
                        "reading has resumed without skipping data",
                        time.monotonic() - self._failure_since,
                        self._committed_offset, os.fsdecode(self.filename),
                    )
                self._committed_offset += len(self.curr_event) + 16
                self._failure_since = None
                self._last_warning_time = None
                self._failure_detail = None

        def __del__(self):
            handle = getattr(self, "file_handle", None)
            if handle is not None:
                handle.close()

    def factory(filename=None, start_offset=0, compression_type=None, status=None):
        options = dict(filename=filename, start_offset=start_offset,
                       compression_type=compression_type, status=status)
        # Preserve the original implementation for non-local filesystems.
        if filename is None or "://" in os.fsdecode(filename):
            return original(**options)
        return ReopeningRecordReader(**options)

    pywrap_tensorflow.PyRecordReader_New = factory
    return original


def install_crc_acceleration():
    # Optional, isolated dependency directory: never modify the training env.
    dependencies = Path(__file__).resolve().parent / "_tensorboard_deps"
    if dependencies.is_dir():
        sys.path.insert(0, str(dependencies))
    try:
        import google_crc32c
    except ImportError:
        return False
    from tensorboard.compat.tensorflow_stub import pywrap_tensorflow

    # Verify the Castagnoli polynomial (zlib.crc32 is a different checksum).
    if google_crc32c.value(b"123456789") != 0xE3069283:
        raise RuntimeError("CRC32C implementation failed the standard test vector")
    pywrap_tensorflow.crc32c = google_crc32c.value
    return True


def main():
    accelerated = install_crc_acceleration()
    install_reader_patch()
    print(f"[CPFS reader] Reopen-on-retry enabled; native CRC32C={accelerated}; "
          f"warn after {STALL_WARNING_SECONDS:g}s without record progress", flush=True)
    from tensorboard import main as tensorboard_main
    tensorboard_main.run_main()


if __name__ == "__main__":
    main()
