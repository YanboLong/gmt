"""Run a script and record Warp module code-generation/build time separately.

Use a fresh WARP_CACHE_PATH to measure cold compilation without deleting the
normal cache. This wrapper does not modify the installed Warp package.
"""
import argparse
import atexit
import json
from pathlib import Path
import runpy
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == '--':
        command = command[1:]
    if not command:
        parser.error('Provide a Python script after --')

    import warp
    from warp._src.context import Module

    original = Module._compile
    entries = []

    def timed_compile(self, *positional, **keyword):
        start = time.perf_counter()
        compiled = original(self, *positional, **keyword)
        if compiled:
            entries.append({'module': self.name, 'compile_s': time.perf_counter() - start})
        return compiled

    def save():
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            'warp_version': warp.__version__,
            'kernel_cache_dir': warp.config.kernel_cache_dir,
            'compiled_module_count': len(entries),
            'total_module_compile_s': sum(entry['compile_s'] for entry in entries),
            'modules': entries,
        }, indent=2) + '\n')

    Module._compile = timed_compile
    atexit.register(save)
    script = Path(command[0]).resolve()
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *command[1:]]
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        save()
        Module._compile = original


if __name__ == '__main__':
    main()
