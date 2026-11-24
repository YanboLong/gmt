"""Bounded, recoverable ENOSPC/EDQUOT handling for optional training outputs.

Never suppress invalid models, permission errors, device errors or collectives.
No unbounded log backlog is retained while storage is unavailable.
"""
from __future__ import annotations

import errno
import functools
import os
from pathlib import Path
import shutil
import time


class StorageUnavailable(OSError):
    def __init__(self, message):
        super().__init__(errno.ENOSPC, message)


def is_storage_full(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
            return True
        error = error.__cause__ or error.__context__
    return False


def free_bytes(path):
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


class StorageGuard:
    def __init__(self, path):
        self.path = str(path)
        self.retry_seconds = float(os.environ.get('GMT_STORAGE_RETRY_SECONDS', '30'))
        self.reserve = int(float(os.environ.get('GMT_STORAGE_RESERVE_GB', '2')) * 1024**3)
        if self.retry_seconds < 0 or self.reserve < 0:
            raise ValueError('Storage retry/reserve must be nonnegative')
        self.blocked = False
        self.retry_at = 0.
        self.warn_at = 0.

    def fail(self, label, error):
        self.blocked = True
        now = time.monotonic()
        self.retry_at = now + self.retry_seconds
        if now >= self.warn_at:
            print(f'[Storage] {label}: persistent writes paused ({error}); training continues; '
                  f'retry in {self.retry_seconds:g}s', flush=True)
            self.warn_at = now + 60

    def ready(self):
        if not self.blocked:
            return True
        if time.monotonic() < self.retry_at:
            return False
        if free_bytes(self.path) < self.reserve:
            self.fail('space probe', 'free space below reserve')
            return False
        return True

    def run(self, label, action):
        try:
            if not self.ready():
                return False
            action()
        except Exception as error:
            if not is_storage_full(error):
                raise
            self.fail(label, error)
            return False
        if self.blocked:
            print(f'[Storage] {label}: writes recovered', flush=True)
        self.blocked = False
        return True


_GUARDS = {}


def storage_guard(path):
    key = os.path.abspath(str(path or '.'))
    return _GUARDS.setdefault(key, StorageGuard(key))


def optional_output(function):
    """Decorate env command diagnostics, never their learning/statistics work."""
    @functools.wraps(function)
    def wrapped(self, *args, **kwargs):
        root = getattr(self._env.cfg, 'log_dir', None) or os.getcwd()
        return storage_guard(root).run(function.__name__, lambda: function(self, *args, **kwargs))
    return wrapped


def append_text(path, text):
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(text)



def repair_event_tail(path, offset=0):
    """Repair only an owned, closed writer's incomplete/corrupt trailing record.

    Start at its last acknowledged flush. Complete records after that offset
    remain intact, including records a live TensorBoard reader already consumed.
    """
    import struct
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
    path = Path(path)
    if not path.exists():
        return
    with path.open('r+b') as stream:
        size = os.fstat(stream.fileno()).st_size
        if offset > size:
            raise ValueError('Event file shrank below last acknowledged flush')
        stream.seek(offset)
        while stream.tell() < size:
            header = stream.read(12)
            if len(header) != 12 or masked_crc32c(header[:8]) != struct.unpack('<I', header[8:])[0]:
                break
            length = struct.unpack('<Q', header[:8])[0]
            if length > size - stream.tell() - 4:
                break
            payload = stream.read(length)
            crc = stream.read(4)
            if masked_crc32c(payload) != struct.unpack('<I', crc)[0]:
                break
            offset = stream.tell()
        if offset != size:
            stream.truncate(offset)
            stream.flush()
            os.fsync(stream.fileno())
            print(f'[Storage] trimmed incomplete event tail: {path.name}, {size-offset} bytes', flush=True)


class ResilientSummaryWriter:
    """Discard a failed TB writer; recreate a NEW event file after recovery.

    An async EventFileWriter remembers its worker exception. Retrying the same
    writer cannot recover it. Flush is explicitly guarded too.
    """
    def __init__(self, factory, guard):
        self.factory, self.guard, self.writer = factory, guard, None
        self.last_flush = time.monotonic()
        self.last_offset = 0
        self.pending_repair = None
        self.checked_previous = False

    def _event_path(self):
        fw = getattr(self.writer, 'file_writer', None)
        return getattr(getattr(fw, 'event_writer', None), '_file_name', None)

    def _call(self, name, *args, **kwargs):
        def action():
            try:
                if self.pending_repair is not None:
                    repair_event_tail(*self.pending_repair)
                    self.pending_repair = None
                if self.writer is None:
                    if not self.checked_previous:
                        # This stable run is exclusively owned by this job. On
                        # restart only its latest event file could be unclosed.
                        previous = sorted(Path(self.guard.path).glob('events.out.tfevents.*'))
                        if previous:
                            repair_event_tail(previous[-1])
                        self.checked_previous = True
                    self.writer = self.factory()
                    path = self._event_path()
                    self.last_offset = os.path.getsize(path) if path else 0
                result = getattr(self.writer, name)(*args, **kwargs)
                if name != 'flush' and time.monotonic() - self.last_flush >= 10:
                    self.writer.flush()
                    self.last_flush = time.monotonic()
                    path = self._event_path()
                    self.last_offset = os.path.getsize(path) if path else 0
                return result
            except Exception as error:
                if is_storage_full(error):
                    path = self._event_path()
                    if path is None and self.writer is None:
                        # Factory can fail while writing the initial event.
                        created = sorted(Path(self.guard.path).glob('events.out.tfevents.*'))
                        if created:
                            path, self.last_offset = str(created[-1]), 0
                    if path:
                        self.pending_repair = (path, self.last_offset)
                    writer, self.writer = self.writer, None
                    if writer is not None:
                        try:
                            writer.close()
                        except Exception as close_error:
                            if not is_storage_full(close_error):
                                raise
                raise
        return self.guard.run('TensorBoard', action)

    def __getattr__(self, name):
        return lambda *args, **kwargs: self._call(name, *args, **kwargs)

    def close(self):
        if self.writer is not None:
            self._call('close')
            self.writer = None
