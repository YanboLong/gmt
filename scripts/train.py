"""Train a GMT task using its algorithm's command-line interface."""

import argparse
import os
import sys
from pathlib import Path

# Every task uses the common GMT launcher, logging, config dump and resume CLI.
_DEFAULT_TRAINER = "rsl_rl/train.py"


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__,
        add_help=False,
        allow_abbrev=False,
        epilog=(
            "Task registration selects the runner inside the common GMT training entrypoint. "
            "Pass --task TASK --help for trainer options. "
            "SuperMimic supports --check to validate configuration without simulation."
        ),
    )
    parser.add_argument("--task", help="Registered Gym task ID")
    parser.add_argument("-h", "--help", action="store_true", help="Show help")
    args, _ = parser.parse_known_args(argv)
    if args.help and not args.task:
        parser.print_help()
        return
    if not args.task:
        parser.error("the following arguments are required: --task")

    if "--check" in argv and args.task not in {
        "Tracking-Flat-A3U-SuperMimic-v0",
        "Tracking-Terrain-A3U-SuperMimic-v0",
        "Tracking-Flat-A3U-SuperMimic-gmt-v0",
        "Tracking-Flat-A3U-SuperMimic-gmt-fall-recovery-v0",
        "Tracking-Terrain-A3U-SuperMimic-gmt-v0",
    }:
        parser.error("--check is currently supported only for SuperMimic tasks")
    script = Path(__file__).resolve().parent / _DEFAULT_TRAINER
    # Replace this process: preserve the interpreter, environment, signals, exit
    # status and unmodified trainer/Hydra arguments without a supervising process.
    os.execv(sys.executable, [sys.executable, str(script), *argv])


if __name__ == "__main__":
    main()
