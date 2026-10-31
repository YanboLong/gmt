"""Sequential bounded 8-GPU trials. Uses a separate experiment and original checkpoint."""

import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

VARIANTS = {
    "baseline_repeat": [],
    "input_grad": ["agent.algorithm.optimize_input_grad=true"],
    "finite_checks": ["agent.algorithm.batch_finite_checks=true"],
    "buffers": ["agent.algorithm.prune_unused_buffers=true"],
    "combined": ["agent.algorithm.optimize_input_grad=true", "agent.algorithm.batch_finite_checks=true", "agent.algorithm.prune_unused_buffers=true"],
    "newton": ["env.sim.use_newton_actuators=true"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, required=True)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--experiment", default="a3u_perf_20261031")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / "logs/rsl_rl" / args.experiment
    assert (output / "source_checkpoint/model_7000.pt").is_file()
    gpu_jobs = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if gpu_jobs:
        raise RuntimeError(f"GPUs already occupied: {gpu_jobs}")
    env = dict(os.environ, GMT_VALIDATE_FINITE="1", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    for variant in args.variants:
        name = variant + args.suffix
        stdout = output / f"{name}.stdout.log"
        if stdout.exists():
            raise FileExistsError(stdout)
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=8",
                   "scripts/train.py", "--task", "Tracking-Flat-A3U-Sonic-v0", "--num_envs", "8192", "--motion_file", "./data",
                   "--distributed", "--viz", "none", "--logger", "tensorboard", "--experiment_name", args.experiment,
                   "--run_name", name, "--resume", "--load_run", "source_checkpoint", "--checkpoint", "model_7000.pt",
                   "--max_iterations", str(args.iterations), "--seed", "42", "agent.save_interval=100000", *VARIANTS[variant]]
        with stdout.open("x") as stream:
            child = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            record = dict(pid=child.pid, command=command, started=time.time(), stdout=str(stdout))
            metadata = output / f"{name}.launch.json"
            metadata.write_text(json.dumps(record, indent=2))
            print(f"START {name} pid={child.pid}", flush=True)
            try:
                returncode = child.wait(timeout=1200)
            except BaseException:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
        record.update(returncode=returncode, ended=time.time())
        metadata.write_text(json.dumps(record, indent=2))
        if returncode:
            raise RuntimeError(f"{name} failed: {returncode}; inspect {stdout}")
        runs = list(output.glob(f"*_{name}/iteration_timings.csv"))
        if len(runs) != 1:
            raise RuntimeError(f"Ambiguous output: {runs}")
        with runs[0].open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == args.iterations, (name, len(rows))
        print(f"DONE {name} iterations={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
