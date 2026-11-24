"""Forward every console byte to DLC; shared-file ENOSPC must not break stdout."""
import os
from pathlib import Path
import sys

# Loading this stdlib-only helper must not import the task package/Isaac or
# allocate a CUDA context in the console-forwarding process.
import importlib.util
helper = Path(__file__).resolve().parents[1] / 'source/whole_body_tracking/whole_body_tracking/utils/storage_safety.py'
spec = importlib.util.spec_from_file_location('gmt_console_storage', helper)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
storage_guard = module.storage_guard


def main():
    path = Path(sys.argv[1])
    guard = storage_guard(path.parent)
    while chunk := os.read(sys.stdin.fileno(), 65536):
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        def append():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('ab') as stream:
                stream.write(chunk)
        guard.run('console mirror (DLC stdout still active)', append)


if __name__ == '__main__':
    main()
