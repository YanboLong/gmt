"""Backfill and follow SuperMimic CSV metrics without loading the simulator or CUDA.

Resume stages share the original global iteration axis. Event timestamps describe
export time: historical CSV rows do not record their original Unix timestamps.
"""

import argparse
import csv
import fcntl
import importlib.util
import json
import math
import time
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

LEGACY_TAGS = {
    "reward": "Train/reward",
    "world_loss": "Loss/world",
    "state_loss": "Loss/state",
    "world_error_last": "Loss/world_error_last",
    "actor_loss": "Loss/actor",
    "critic_loss": "Loss/critic",
    "imagination_survival": "Train/imagination_survival",
    "learning_rate": "Train/learning_rate",
    "failure_fraction": "Train/failure_fraction",
    "episodes_ended": "Train/episodes_ended",
    "episode_length_mean": "Train/episode_length_mean_steps",
    "sim_steps": "Perf/sim_steps",
    "env_steps_per_s": "Perf/env_steps_per_s",
    "gpu_allocated_gib": "Perf/gpu_allocated_gib",
    "gpu_peak_gib": "Perf/gpu_peak_gib",
    **{
        key: f"Time/{key}"
        for key in ("iteration_s", "collection_s", "world_update_s", "policy_update_s", "checkpoint_s", "wall_s")
    },
}


def metric_tags_for_run(run, fields):
    """Use the run's saved logging schema; infer only historical schemas.

    Load the pure helper by path: importing whole_body_tracking would register
    simulator tasks, which this offline exporter deliberately does not require.
    """
    protocol_path = run / "metrics_protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    if "tags" in protocol:
        tags = protocol["tags"]
        if not isinstance(tags, dict) or not all(
            isinstance(key, str) and isinstance(tag, str) and tag for key, tag in tags.items()
        ):
            raise ValueError(f"Invalid saved metric tags: {protocol_path}")
        return tags
    if "mean_reward" not in fields and "mean_step_reward" not in fields:
        return {
            **LEGACY_TAGS,
            "mean_noise_std": "Policy/mean_noise_std",
            "mean_action_std": "Policy/mean_action_std",
        }
    helper_path = (Path(__file__).resolve().parents[2] / "source/whole_body_tracking/whole_body_tracking"
                   / "supermimic/metrics.py")
    spec = importlib.util.spec_from_file_location("_supermimic_metric_tags", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    config_path = run / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    window = protocol.get("world_prediction_window", config.get("world_window", 8))
    rewards = sorted({key.split("/", 1)[1] for key in fields
                      if key.startswith(("episode_reward/", "imagination_reward/"))})
    tags = helper.metric_tags(int(window), rewards)
    for key in fields:
        if key.startswith("motion/"):
            tags[key] = f"Metrics/{key}"
        elif key.startswith("termination/"):
            tags[key] = "Episode_Termination/" + key.split("/", 1)[1]
    tags.update({
        "mean_noise_std": "Policy/mean_noise_std",
        "root_position_error": "Tracking/root_position_error_m",
        # Historical v2 recorded imagined actions under this ambiguous column.
        "action_abs_mean": "Imagination/action_abs_mean",
        "imagination_action_abs_mean": "Imagination/action_abs_mean",
        "physics_invalid_steps": "Train/physics_invalid_steps",
        "recovery_survival_time": "Train/recovery_survival_time",
        "recovery_steps": "Train/recovery_sample_count",
        "recovery_episodes_ended": "Train/recovery_episodes_ended",
        "perception_loss": "Perception/height_mse",
        "perception_rmse_m": "Perception/height_rmse_m",
        "perception_known_fraction": "Perception/known_fraction",
        "perception_grad_norm": "Loss/perception_grad_norm",
        "imagination_known_fraction": "Imagination/observed_map_fraction",
        "reference_ik_error_m": "Terrain/reference_ik_error_m",
        "reference_foot_clearance_m": "Terrain/reference_foot_clearance_m",
        "terrain_level_mean": "Terrain/level_mean",
        "camera_age_s": "Perception/camera_age_s",
        "odometry_error_m": "Perception/short_term_odometry_error_m",
    })
    return tags


def source_runs(state):
    """Include the active stage before the supervisor adds it to completed runs."""
    runs = [Path(run) for run in state["runs"]]
    command = state.get("command", [])
    if state.get("status") == "training" and "--run_name" in command:
        parent = Path(command[command.index("--log_dir") + 1])
        name = command[command.index("--run_name") + 1]
        active = sorted(parent.glob(f"*_{name}"))
        if len(active) > 1:
            raise ValueError(f"Ambiguous active run: {active}")
        runs.extend(active)
    return list(dict.fromkeys(run.resolve() for run in runs))


class Exporter:
    def __init__(self, output):
        self.output = output
        self.last_train = self.last_eval = 0
        self.cursors = {}
        # Recover from actual events, including a stop after event flush but before
        # status.json was updated. One complete event contains every metric in a row.
        for path in sorted(output.glob("events.out.tfevents.*")):
            for event in LegacyEventFileLoader(str(path)).Load():
                tags = {value.tag for value in event.summary.value}
                if tags & {"Train/policy_phase", "Train/reward", "Train/mean_reward", "Train/mean_step_reward"}:
                    self.last_train = max(self.last_train, event.step)
                if "Eval/mean_normalized_return" in tags:
                    self.last_eval = max(self.last_eval, event.step)
        self.writer = EventFileWriter(str(output), max_queue_size=100, flush_secs=5)

    def event(self, step, values):
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError(f"Nonfinite metric at iteration {step}")
        self.writer.add_event(
            Event(
                wall_time=time.time(),
                step=step,
                summary=Summary(value=[Summary.Value(tag=tag, simple_value=value) for tag, value in values.items()]),
            )
        )

    def training(self, run):
        path = run / "metrics.csv"
        if not path.exists():
            return 0
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        offset, fields, previous_identity = self.cursors.get(path, (0, None, identity))
        if identity != previous_identity or stat.st_size < offset:
            raise ValueError(f"Metrics were replaced or truncated: {path}")
        count = 0
        tags = metric_tags_for_run(run, fields) if fields is not None else None
        with path.open("rb") as stream:
            stream.seek(offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line.endswith(b"\n"):
                    offset = start  # Leave a partially written final row for the next poll.
                    break
                cells = next(csv.reader([line.decode("utf-8")]))
                if fields is None:
                    fields = cells
                    if not {"iteration", "phase"}.issubset(fields):
                        raise ValueError(f"Missing metric columns: {path}")
                    tags = metric_tags_for_run(run, fields)
                else:
                    if len(cells) != len(fields):
                        raise ValueError(f"Incomplete CSV row: {path}:{start}")
                    row = dict(zip(fields, cells, strict=True))
                    step = int(row["iteration"])
                    if step > self.last_train:
                        if self.last_train and step != self.last_train + 1:
                            raise ValueError(f"Noncontiguous training steps: {self.last_train} -> {step}")
                        values = {tag: float(row[key]) for key, tag in tags.items() if row.get(key)}
                        if row["phase"] not in ("world_warmup", "policy"):
                            raise ValueError(f"Unknown training phase: {row['phase']}")
                        values["Train/policy_phase"] = float(row["phase"] == "policy")
                        self.event(step, values)
                        self.last_train = step
                        count += 1
                offset = stream.tell()
        self.cursors[path] = (offset, fields, identity)
        return count

    def evaluations(self, state):
        count = 0
        for row in sorted(state.get("evaluations", []), key=lambda row: row["iteration"]):
            step = row["iteration"]
            if step <= self.last_eval:
                continue
            self.event(
                step,
                {
                    f"Eval/{key}": float(row[key])
                    for key in ("mean_normalized_return", "success_rate", "completed", "failed", "motions")
                },
            )
            self.last_eval = step
            count += 1
        return count

    def sync(self, runs, state):
        training_rows = sum(self.training(run) for run in runs)
        evaluation_rows = self.evaluations(state)
        self.writer.flush()
        status = dict(
            last_training_iteration=self.last_train,
            last_evaluation_iteration=self.last_eval,
            new_training_rows=training_rows,
            new_evaluation_rows=evaluation_rows,
            updated_at_unix=time.time(),
            source_runs=list(map(str, runs)),
        )
        temporary = self.output / "status.tmp"
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(self.output / "status.json")
        if training_rows or evaluation_rows:
            print(json.dumps({k: v for k, v in status.items() if k != "source_runs"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--state", type=Path, help="Experiment state.json; includes future resumed stages")
    source.add_argument("--runs", nargs="+", type=Path, help="Ordered runs from one training/resume chain")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--watch", action="store_true", help="Keep syncing every --interval seconds")
    parser.add_argument("--interval", type=float, default=10)
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be finite and positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another exporter is writing to this output directory")
        source = (
            {"state": str(args.state.resolve())}
            if args.state
            else {"runs": list(map(str, (run.resolve() for run in args.runs)))}
        )
        metadata = dict(
            source=source,
            format_version=2,
            step="original global training iteration",
            wall_time="export time, not historical training time",
            reward="legacy reward/current mean_step_reward: per-control-step; mean_reward: rolling completed-episode return",
            metric_tags="saved metrics_protocol.json tags are authoritative; historical CSVs use schema-aware fallback",
            action_std="mean_action_std is empirical actor-output std; mean_noise_std remains exploration-distribution std",
            evaluation="formal full-library evaluation summaries from supervisor state only",
        )
        manifest = args.output / "source.json"
        if manifest.exists() and json.loads(manifest.read_text()) != metadata:
            parser.error("Output belongs to another source or exporter version; choose a new output directory")
        if not manifest.exists() and any(args.output.glob("events.out.tfevents.*")):
            parser.error("Output contains events without source metadata; choose a new output directory")
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        exporter = Exporter(args.output)
        try:
            while True:
                state = json.loads(args.state.read_text()) if args.state else {}
                runs = source_runs(state) if args.state else [run.resolve() for run in args.runs]
                exporter.sync(runs, state)
                if not args.watch:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            pass
        finally:
            exporter.writer.close()


if __name__ == "__main__":
    main()
