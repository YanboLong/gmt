"""Continue an authorized full-data experiment in serial train/evaluate/deploy stages.

This supervisor never marks the user goal complete. It stops for human/agent review
on a measured plateau, failure, source/data change, or the configured iteration limit.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Import only the pure-Python helper: importing the parent package would load
# simulator plugins and could create an unwanted CUDA context in the supervisor.
sys.path.insert(0, str(REPO / "source/whole_body_tracking/whole_body_tracking/supermimic"))
from metrics import assess_convergence


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_report(path):
    data = json.loads(path.read_text())
    rows, summary = data["motions"], data["summary"]
    if not rows or len(rows) != summary["motions"]:
        raise ValueError("Incomplete full-library evaluation")
    if any(not math.isfinite(row["normalized_return"]) for row in rows):
        raise ValueError("Nonfinite full-library return")
    completed = sum(row["completed"] for row in rows)
    failed = sum(row["failed"] for row in rows)
    if completed + failed != len(rows) or completed != summary["completed"] or failed != summary["failed"]:
        raise ValueError("Evaluation totals do not match individual motions")
    average = sum(row["normalized_return"] for row in rows) / len(rows)
    if abs(average - summary["mean_normalized_return"]) > 1e-10:
        raise ValueError("Evaluation return summary does not match individual motions")
    if abs(completed / len(rows) - summary["success_rate"]) > 1e-10:
        raise ValueError("Evaluation success summary does not match individual motions")
    return data


def process_identity(pid):
    proc = Path("/proc") / str(pid)
    try:
        fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return fields[19], (proc / "cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return None


def blocking_gpu_pids(pids, shared, identify=process_identity):
    """Permit only explicitly shared, still-identical processes; reject PID reuse."""
    return [pid for pid in pids if pid not in shared or shared[pid] is None or identify(pid) != shared[pid]]


class Experiment:
    def __init__(self, args):
        self.args = args
        self.output = args.output.resolve()
        self.root = args.initial_run.resolve().parent.parent
        self.runs = [path.resolve() for path in args.previous_run] + [args.initial_run.resolve()]
        self.record = json.loads((self.runs[0] / "experiment.json").read_text())
        self.protocol = self.record["convergence_protocol"]
        self.config = json.loads((args.initial_run / "config.json").read_text())
        self.target = self.config["max_iterations"]
        self.dataset = Path(self.record["dataset"])
        reports = [(path, read_report(path)) for path in args.initial_evaluation]
        initial = reports[0][1]
        self.library = [(row["motion_file"], row["frames"]) for row in initial["motions"]]
        self.evaluations = []
        for path, report in reports:
            checkpoint = Path(report["summary"]["checkpoint"]).resolve()
            if checkpoint.parent not in self.runs or checkpoint.name != "model_final.pt" or not checkpoint.is_file():
                raise ValueError("Initial evaluations must use final checkpoints from the supplied completed runs")
            if [(row["motion_file"], row["frames"]) for row in report["motions"]] != self.library:
                raise ValueError("Initial evaluation motion inventories differ")
            for key in ("seed", "protocol"):
                if report["summary"][key] != initial["summary"][key]:
                    raise ValueError(f"Initial evaluation {key} differs")
            iteration = json.loads((checkpoint.parent / "completion.json").read_text())["iteration"]
            self.evaluations.append(dict(iteration=iteration, report=str(path.resolve()), **report["summary"]))
        self.evaluations.sort(key=lambda row: row["iteration"])
        if len({row["iteration"] for row in self.evaluations}) != len(self.evaluations):
            raise ValueError("Duplicate initial evaluations")
        self.shared_gpu = {pid: process_identity(pid) for pid in args.shared_gpu_pid}
        self.env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        self.env.setdefault("MPLCONFIGDIR", "/tmp/gmt_supermimic_mpl")
        self.env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/gmt_supermimic_inductor")
        self.child = None
        self.state = dict(
            status="initializing",
            target_iteration=self.target,
            runs=[str(p) for p in self.runs],
            resource_policy=dict(
                gpu_min_free_mib=args.gpu_min_free_mib,
                shared_gpu_processes=[
                    dict(pid=pid, start_time_ticks=identity[0], command=b" ".join(identity[1]).decode())
                    for pid, identity in self.shared_gpu.items()
                    if identity is not None
                ],
            ),
        )
        self.fingerprint = self.inputs_fingerprint()

    def inputs_fingerprint(self):
        package = REPO / "source/whole_body_tracking/whole_body_tracking"
        paths = list((package / "supermimic").rglob("*.py")) + list((package / "tasks/supermimic").rglob("*.py"))
        paths += [
            package / relative
            for relative in (
                "robots/a3u.py",
                "robots/a3u_names.py",
                "robots/actuator.py",
                "tasks/tracking/presets.py",
                "tasks/tracking/mdp/commands.py",
                "utils/motion_data.py",
            )
        ]
        hashes = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
        motions = [
            (file, frames, Path(file).stat().st_size, Path(file).stat().st_mtime_ns) for file, frames in self.library
        ]
        return dict(source=hashes, motion_manifest_sha256=hashlib.sha256(json.dumps(motions).encode()).hexdigest())

    def update(self, **fields):
        self.state.update(fields, updated_at=datetime.now(UTC).isoformat())
        write_json(self.output / "state.json", self.state)

    def verify_inputs(self):
        if self.inputs_fingerprint() != self.fingerprint:
            raise RuntimeError("Source or motion data changed; review experiment configuration before continuing")
        if shutil.disk_usage(self.root).free < 10 * 1024**3:
            raise RuntimeError("Less than 10 GiB free; review generated checkpoints before continuing")

    def wait_existing(self):
        identity = process_identity(self.args.existing_pid)
        if identity is not None:
            command = b" ".join(identity[1]).decode()
            if "scripts/supermimic/train.py" not in command or f"--max_iterations {self.target}" not in command:
                raise ValueError("Existing PID is not the expected training stage")
        self.update(status="waiting_existing_training", child_pid=self.args.existing_pid)
        while identity is not None:
            current = process_identity(self.args.existing_pid)
            if current is None:
                break
            if current != identity:
                raise RuntimeError("Existing PID was reused; inspect stage completion")
            metrics = self.runs[-1] / "metrics.csv"
            with metrics.open() as stream:
                last = list(csv.DictReader(stream))[-1]
            self.update(last_training_iteration=int(last["iteration"]), last_training_reward=float(last["reward"]))
            time.sleep(10)
        self.update(child_pid=None)

    def wait_gpu(self):
        while True:
            occupied = subprocess.check_output(
                ["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
            ).strip()
            pids = [int(pid) for pid in occupied.splitlines()]
            blocked = blocking_gpu_pids(pids, self.shared_gpu)
            free = int(
                subprocess.check_output(
                    ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
                ).strip()
            )
            if not blocked and free >= self.args.gpu_min_free_mib:
                return
            self.update(status="waiting_gpu", occupied_gpu_pids=pids, blocking_gpu_pids=blocked, free_gpu_mib=free)
            time.sleep(10)

    def run(self, command, log, status, gpu=False):
        self.verify_inputs()
        if gpu:
            self.wait_gpu()
        env = self.env if gpu else dict(self.env, CUDA_VISIBLE_DEVICES="")
        self.update(status=status, command=command, log=str(log), child_pid=None)
        started = time.perf_counter()
        with log.open("w") as stream:
            self.child = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
            self.update(child_pid=self.child.pid)
            code = self.child.wait()
        self.child = None
        self.update(child_pid=None, last_phase_wall_s=time.perf_counter() - started)
        if code:
            raise RuntimeError(f"{status} failed with exit code {code}: {log}")

    def rewards(self):
        result = {}
        for directory in self.runs:
            with (directory / "metrics.csv").open() as stream:
                for row in csv.DictReader(stream):
                    result[int(row["iteration"])] = float(row["reward"])
        return result

    def completed_stage(self):
        """Validate a completed train/evaluate/deploy boundary before taking over."""
        current = self.runs[-1]
        checkpoint = current / "model_final.pt"
        completion = json.loads((current / "completion.json").read_text())
        if completion["iteration"] != self.target or self.evaluations[-1]["iteration"] != self.target:
            raise ValueError("The current stage needs both completed training and a full evaluation")
        if self.evaluations[-1]["checkpoint"] != str(checkpoint):
            raise ValueError("The latest evaluation does not match the completed stage")
        deployment = json.loads((self.root / f"deploy_suite_{self.target}/summary.json").read_text())
        suite = json.loads(self.args.suite.read_text())
        if deployment["checkpoint"] != str(checkpoint) or [
            (row["name"], row["motion"]) for row in deployment["motions"]
        ] != [(row["name"], row["motion_file"]) for row in suite["motions"]]:
            raise ValueError("The completed stage is missing the complete fixed deployment suite")
        assessment = assess_convergence(
            self.evaluations, self.rewards(), self.protocol, self.config["world_only_iterations"]
        )
        return checkpoint, assessment

    def stage(self):
        current = self.runs[-1]
        completion = json.loads((current / "completion.json").read_text())
        if completion["iteration"] != self.target:
            raise RuntimeError("Training did not complete the expected stage")
        self.update(last_training_iteration=self.target)
        checkpoint = current / "model_final.pt"
        report = self.root / f"evaluation_{self.target}.json"
        if report.exists():
            raise RuntimeError(f"Refusing to overwrite an existing evaluation: {report}")
        self.run(
            [
                sys.executable,
                "-u",
                "scripts/supermimic/evaluate.py",
                "--checkpoint",
                str(checkpoint),
                "--motion_file",
                str(self.dataset),
                "--num_envs",
                str(self.record["num_envs"]),
                "--device",
                "cuda:0",
                "--viz",
                "none",
                "--seed",
                str(self.record["seed"]),
                "--output",
                str(report),
            ],
            self.output / f"evaluate_{self.target}.log",
            "evaluating",
            gpu=True,
        )
        evaluated = read_report(report)
        if [(row["motion_file"], row["frames"]) for row in evaluated["motions"]] != self.library:
            raise RuntimeError("Evaluation motion inventory changed")
        if evaluated["summary"]["checkpoint"] != str(checkpoint):
            raise RuntimeError("Evaluation checkpoint mismatch")
        self.evaluations.append(dict(iteration=self.target, report=str(report), **evaluated["summary"]))
        assessment = assess_convergence(
            self.evaluations, self.rewards(), self.protocol, self.config["world_only_iterations"]
        )
        write_json(
            self.root / "convergence.json",
            dict(checkpoints=self.evaluations, protocol=self.protocol, assessment=assessment),
        )
        self.run(
            [
                sys.executable,
                "-u",
                "scripts/supermimic/evaluate_deploy_suite.py",
                "--checkpoint",
                str(checkpoint),
                "--suite",
                str(self.args.suite.resolve()),
                "--output",
                str(self.root / f"deploy_suite_{self.target}"),
            ],
            self.output / f"deploy_{self.target}.log",
            "deployment_evaluation",
        )
        self.run(
            [
                sys.executable,
                "scripts/supermimic/summarize.py",
                *map(str, self.runs),
                "--output",
                str(self.root / "training_report"),
            ],
            self.output / f"summary_{self.target}.log",
            "summarizing",
        )
        self.update(evaluations=self.evaluations, convergence=assessment)
        return checkpoint, assessment

    def train_next(self, checkpoint):
        self.target += self.protocol["evaluation_interval_iterations"]
        if self.target > self.args.iteration_limit:
            self.update(status="iteration_limit_requires_review")
            return False
        name = f"bones_full_v2_until_{self.target}"
        parent = self.args.initial_run.resolve().parent
        before = set(parent.iterdir())
        self.update(target_iteration=self.target)
        self.run(
            [
                sys.executable,
                "-u",
                "scripts/train.py",
                "--task",
                "Tracking-Flat-A3U-SuperMimic-v0",
                "--motion_file",
                str(self.dataset),
                "--num_envs",
                str(self.record["num_envs"]),
                "--device",
                "cuda:0",
                "--viz",
                "none",
                "--max_iterations",
                str(self.target),
                "--run_name",
                name,
                "--log_dir",
                str(parent),
                "--resume",
                str(checkpoint),
            ],
            self.output / f"train_{self.target}.log",
            "training",
            gpu=True,
        )
        created = [path for path in parent.iterdir() if path not in before and path.name.endswith("_" + name)]
        if len(created) != 1:
            raise RuntimeError("Cannot uniquely identify the new training run")
        self.runs.append(created[0])
        record = dict(self.record, stage_target_iteration=self.target, resume_checkpoint=str(checkpoint))
        record["training_log"] = str(self.output / f"train_{self.target}.log")
        write_json(created[0] / "experiment.json", record)
        self.update(runs=list(map(str, self.runs)))
        return True

    def execute(self):
        self.output.mkdir(parents=True, exist_ok=False)
        with (self.root / ".experiment.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write_json(self.output / "inputs.json", self.fingerprint)
            try:
                if self.args.resume_completed_stage:
                    checkpoint, assessment = self.completed_stage()
                    self.update(
                        last_training_iteration=self.target, evaluations=self.evaluations, convergence=assessment
                    )
                    if assessment["plateau"]:
                        self.update(status="plateau_requires_review")
                        return
                    if not self.train_next(checkpoint):
                        return
                else:
                    self.wait_existing()
                while True:
                    checkpoint, assessment = self.stage()
                    if assessment["plateau"]:
                        self.update(status="plateau_requires_review")
                        break
                    if not self.train_next(checkpoint):
                        break
            except BaseException as error:
                self.update(status="error", error=f"{type(error).__name__}: {error}")
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial_run", type=Path, required=True)
    parser.add_argument("--previous_run", type=Path, action="append", required=True)
    parser.add_argument("--initial_evaluation", type=Path, action="append", required=True)
    parser.add_argument("--existing_pid", type=int)
    parser.add_argument(
        "--resume_completed_stage",
        action="store_true",
        help="Continue only after the initial stage has completed training, full evaluation and deployment",
    )
    parser.add_argument(
        "--shared_gpu_pid",
        type=int,
        action="append",
        default=[],
        help="Explicitly permit a verified desktop/display PID while its process identity remains unchanged",
    )
    parser.add_argument(
        "--gpu_min_free_mib",
        type=int,
        default=18432,
        help="Require this much free GPU memory before a GPU phase (18 GiB for this experiment)",
    )
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iteration_limit", type=int, default=320000)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.gpu_min_free_mib <= 0:
        parser.error("--gpu_min_free_mib must be positive")
    if args.resume_completed_stage == (args.existing_pid is not None):
        parser.error("Choose exactly one of --existing_pid and --resume_completed_stage")
    experiment = Experiment(args)
    if args.check:
        if args.resume_completed_stage:
            experiment.completed_stage()
        print(
            json.dumps(
                dict(
                    target=experiment.target,
                    motions=len(experiment.library),
                    initial_evaluated_iterations=[row["iteration"] for row in experiment.evaluations],
                    protocol=experiment.protocol,
                ),
                indent=2,
            )
        )
    else:
        experiment.execute()
