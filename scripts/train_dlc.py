"""DLC node entrypoint: translate node coordinates into torchrun worker ranks.

Invoke once per DLC node, using an explicit Python executable from your image.
DLC WORLD_SIZE/RANK describe nodes here; torchrun replaces them with GPU-process
coordinates in the training workers. No simulator or torch is imported here.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path


def launch_spec(argv=None, environ=None):
    env = dict(os.environ if environ is None else environ)
    if "LOCAL_RANK" in env:
        raise ValueError("train_dlc.py runs once per node, outside torchrun; nested launch is unsupported")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--nnodes", type=int, default=int(env.get("NNODES", env.get("WORLD_SIZE", "1"))))
    parser.add_argument("--node-rank", type=int, default=int(env.get("NODE_RANK", env.get("RANK", "0"))))
    parser.add_argument("--nproc-per-node", type=int, default=int(env.get("GPU_NUM_PER_NODE", "1")))
    parser.add_argument("--master-addr", default=env.get("MASTER_ADDR"))
    parser.add_argument("--master-port", type=int, default=int(env.get("MASTER_PORT", "29500")))
    parser.add_argument("--python", default=sys.executable, help="Python interpreter with GMT/Isaac Lab installed")
    parser.add_argument("--log-root", help="Absolute shared directory for experiments (CPFS on DLC)")
    parser.add_argument("--dry-run", action="store_true", help="Print command and cwd without launching workers")
    parser.add_argument("training_args", nargs=argparse.REMAINDER, help="Training arguments after --")
    args = parser.parse_args(argv)
    if args.nnodes < 1 or args.nproc_per_node < 1 or not 0 <= args.node_rank < args.nnodes:
        raise ValueError("Invalid node count, node rank or GPU count")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("Invalid MASTER_PORT")
    if args.nnodes > 1 and not args.master_addr:
        raise ValueError("MASTER_ADDR is required for multi-node training")
    if args.nnodes > 1 and args.master_addr in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Multi-node MASTER_ADDR must be reachable from every node")
    training_args = args.training_args
    if training_args[:1] == ["--"]:
        training_args = training_args[1:]
    if not any(arg in {"--task", "--config"} or arg.startswith(("--task=", "--config=")) for arg in training_args):
        training_args = ["--task", "Tracking-Flat-A3U-Sonic-v1", *training_args]
    if "--distributed" not in training_args:
        training_args = ["--distributed", *training_args]
    root = Path(__file__).resolve().parents[1]
    if args.log_root:
        if not Path(args.log_root).is_absolute():
            raise ValueError("--log-root must be an absolute shared-storage path")
        env["GMT_TRAINING_LOG_ROOT"] = args.log_root
    # Source, CWD and noninteractive environment are explicit: DLC does not load
    # the DSW user's .bashrc. Do not rewrite HOME or hard-code NIC/eRDMA settings.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root / "source/whole_body_tracking"), env.get("PYTHONPATH")]))
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    command = [
        args.python, "-m", "torch.distributed.run",
        f"--nnodes={args.nnodes}", f"--nproc_per_node={args.nproc_per_node}",
        f"--node_rank={args.node_rank}", f"--master_addr={args.master_addr or '127.0.0.1'}",
        f"--master_port={args.master_port}", "--max_restarts=0",
        str(root / "scripts/train.py"), *training_args,
    ]
    return args, root, command, env


def main(argv=None):
    args, root, command, env = launch_spec(argv)
    print(json.dumps({"cwd": str(root), "command": shlex.join(command),
                      "nodes": args.nnodes, "node_rank": args.node_rank,
                      "gpu_workers": args.nnodes * args.nproc_per_node}, ensure_ascii=False), flush=True)
    if not args.dry_run:
        os.chdir(root)
        os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
