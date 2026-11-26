"""Expand one experiment YAML into the common trainer CLI, without simulator imports.

Precedence: task defaults < YAML < GMT_* overrides < explicit CLI arguments.
Data paths stay relative to the original YAML; only run/initialization paths are
resolved here. All values are passed as argv entries, never evaluated by a shell.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path

import yaml


DEFAULTS = {
    "task": "Tracking-Flat-A3U-Sonic-v1", "run_name": "gmt_test03", "seed": 42,
    "num_envs": 12288, "max_iterations": 100000, "save_interval": 500,
    "logger": "tensorboard", "log_project_name": "gmt",
    "log_root": "/mnt/workspace/yanbo/src/gmt/logs/rsl_rl",
    "init_checkpoint": None, "resume_run": None, "checkpoint": "latest", "auto_resume": True,
    "pool": {"interval_iterations": 250, "sync_interval_iterations": 200,
             "max_motions_per_rank": 1024, "max_frames_per_rank": 4000000, "load_stagger_seconds": 2},
    "overrides": {},
}
ENV_FIELDS = {
    "GMT_RUN_NAME": "run_name", "GMT_NUM_ENVS": "num_envs", "GMT_MAX_ITERATIONS": "max_iterations",
    "GMT_SAVE_INTERVAL": "save_interval", "GMT_SEED": "seed", "GMT_LOGGER": "logger",
    "GMT_LOG_PROJECT_NAME": "log_project_name", "GMT_LOGS": "log_root",
    "GMT_INIT_CHECKPOINT": "init_checkpoint", "GMT_RESUME_RUN": "resume_run",
    "GMT_CHECKPOINT": "checkpoint", "GMT_AUTO_RESUME": "auto_resume",
    "GMT_POOL_INTERVAL_ITERATIONS": "pool.interval_iterations",
    "GMT_NATIVE_SYNC_INTERVAL_ITERATIONS": "pool.sync_interval_iterations",
}
CLI_FIELDS = {"task": "task", "run_name": "run_name", "seed": "seed", "num_envs": "num_envs",
              "max_iterations": "max_iterations", "logger": "logger", "log_project_name": "log_project_name",
              "init_checkpoint": "init_checkpoint", "load_run": "resume_run", "checkpoint": "checkpoint"}
INTEGER_FIELDS = {"seed", "num_envs", "max_iterations", "save_interval"}
POOL_OVERRIDES = {
    "interval_iterations": "pool_interval_iterations", "sync_interval_iterations": "native_sync_interval_iterations",
    "max_motions_per_rank": "max_motions_per_rank", "max_frames_per_rank": "max_frames_per_rank",
    "load_stagger_seconds": "load_stagger_seconds",
}


def _boolean(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"1", "true", "0", "false"}:
        return value.lower() in {"1", "true"}
    raise ValueError(f"Expected true/false, got {value!r}")


def _integer(value, key, minimum=1):
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer >= {minimum}")
    parsed = int(value)
    if (not isinstance(value, (int, str)) or parsed < minimum):
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return parsed


def read_experiment(path, environ=None):
    path = Path(path).expanduser().resolve()
    env = os.environ if environ is None else environ
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "data" not in raw:
        raise ValueError("Training YAML must contain a data mapping (index and datasets)")
    unknown = set(raw) - set(DEFAULTS) - {"data"}
    if unknown:
        raise ValueError(f"Unknown training fields: {sorted(unknown)}")
    if not isinstance(raw["data"], dict) or not {"index", "datasets"} <= raw["data"].keys():
        raise ValueError("data must contain index and datasets")
    cfg = copy.deepcopy(DEFAULTS)
    cfg.update(raw)
    if not isinstance(cfg["pool"], dict) or set(cfg["pool"]) - set(DEFAULTS["pool"]):
        raise ValueError("Unknown pool configuration; see config/a3u/training.yaml")
    cfg["pool"] = {**DEFAULTS["pool"], **cfg["pool"]}
    for name in ("GMT_DATA_CONFIG", "GMT_MOTION_INDEX", "GMT_SAMPLING_CONFIG", "GMT_AUTO_RESUME_RUN"):
        if env.get(name):
            raise ValueError(f"Remove {name}; use GMT_TRAINING_CONFIG and training.yaml fields")
    for variable, field in ENV_FIELDS.items():
        if variable not in env:
            continue
        value = env[variable]
        if field.startswith("pool."):
            cfg["pool"][field.split(".", 1)[1]] = value
        else:
            cfg[field] = value or (None if field in {"init_checkpoint", "resume_run"} else value)
    return path, cfg


def validate_experiment(cfg, path):
    for field in INTEGER_FIELDS:
        cfg[field] = _integer(cfg[field], field, 0 if field == "seed" else 1)
    cfg["auto_resume"] = _boolean(cfg["auto_resume"])
    for field in POOL_OVERRIDES:
        value = cfg["pool"][field]
        if field == "load_stagger_seconds":
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError("pool.load_stagger_seconds must be finite and nonnegative")
            cfg["pool"][field] = float(value)
        else:
            cfg["pool"][field] = _integer(value, f"pool.{field}")
    for field in ("task", "run_name", "log_project_name", "log_root"):
        if not isinstance(cfg[field], str) or not cfg[field].strip():
            raise ValueError(f"{field} must be a nonempty string")
    if Path(cfg["run_name"]).name != cfg["run_name"] or cfg["run_name"] in {".", ".."}:
        raise ValueError("run_name must be a directory name, not a path")
    if cfg["logger"] not in {"tensorboard", "wandb", "swanlab", "neptune"}:
        raise ValueError("logger must be tensorboard, wandb, swanlab or neptune")
    for field in ("init_checkpoint", "resume_run"):
        if cfg[field] is not None and (not isinstance(cfg[field], str) or not cfg[field]):
            raise ValueError(f"{field} must be a nonempty string or null")
    if cfg["init_checkpoint"] and cfg["resume_run"]:
        raise ValueError("init_checkpoint and resume_run are mutually exclusive; set the unused field to null")
    if cfg["checkpoint"] != "latest":
        import re
        if not isinstance(cfg["checkpoint"], str) or not re.fullmatch(r"model_\d+(?:\.pt)?", cfg["checkpoint"]):
            raise ValueError("checkpoint must be latest or model_N (optionally .pt)")
        if not cfg["resume_run"]:
            raise ValueError("checkpoint selects a resume_run; use init_checkpoint for weights-only initialization")
    if cfg["resume_run"] and (Path(cfg["resume_run"]).name != cfg["resume_run"] or cfg["resume_run"] in {".", ".."}):
        raise ValueError("resume_run must name an existing run under the experiment log directory")
    for field in ("log_root", "init_checkpoint"):
        if cfg[field]:
            cfg[field] = str((path.parent / Path(cfg[field]).expanduser()).resolve())
    if not isinstance(cfg["overrides"], dict):
        raise ValueError("overrides must be an env.* / agent.* mapping")
    managed = {"agent.run_name", "agent.seed", "agent.max_iterations", "agent.save_interval", "agent.logger",
               "agent.wandb_project", "agent.neptune_project", "agent.swanlab_project",
               "agent.resume", "agent.load_run", "agent.load_checkpoint", "agent.init_checkpoint",
               "agent.iterations_are_total", "env.scene.num_envs", "env.commands.motion.motion_file",
               "env.commands.motion.sampling_config"}
    managed.update("env.commands.motion." + field for field in POOL_OVERRIDES.values())
    for key in cfg["overrides"]:
        if not isinstance(key, str) or not key.startswith(("env.", "agent.")) or key in managed:
            raise ValueError(f"Use the dedicated YAML field for managed parameter, or env.*/agent.* override: {key}")
    return cfg


def expand_training_config(argv, environ=None):
    """Return trainer argv, environment, and resolved experiment; no filesystem writes."""
    env = dict(os.environ if environ is None else environ)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config")
    for option in CLI_FIELDS:
        parser.add_argument("--" + option)
    parser.add_argument("--resume", nargs="?", const="true")
    parser.add_argument("--motion_file")
    args, remaining = parser.parse_known_args(argv)
    if not args.config:
        return list(argv), env, None
    path, cfg = read_experiment(args.config, env)
    # Route managed Hydra spellings through the same fields as argparse. If
    # left in Hydra while also emitting --num_envs/--seed, those generated CLI
    # defaults would silently win later in the trainer.
    hydra_fields = {"agent." + key: value for key, value in CLI_FIELDS.items()
                    if key not in {"task", "num_envs", "log_project_name", "checkpoint"}}
    hydra_fields.update({"env.scene.num_envs": "num_envs", "agent.load_checkpoint": "checkpoint",
                         "agent.save_interval": "save_interval", "agent.wandb_project": "log_project_name",
                         "agent.neptune_project": "log_project_name", "agent.swanlab_project": "log_project_name"})
    hydra_fields.update({"env.commands.motion." + target: "pool." + key
                         for key, target in POOL_OVERRIDES.items()})
    rest = []
    resume_switch = args.resume
    for token in remaining:
        key, separator, raw = token.partition("=")
        if separator and key in hydra_fields:
            field = hydra_fields[key]
            value = yaml.safe_load(raw)
            if field.startswith("pool."):
                cfg["pool"][field.split(".", 1)[1]] = value
            else:
                cfg[field] = value
        elif separator and key == "agent.resume":
            resume_switch = yaml.safe_load(raw)
        elif separator and key in {"env.commands.motion.motion_file", "env.commands.motion.sampling_config",
                                   "agent.iterations_are_total"}:
            raise ValueError(f"{key} is managed by --config; edit data or max_iterations in the YAML")
        else:
            rest.append(token)
    remaining = rest
    for option, field in CLI_FIELDS.items():
        value = getattr(args, option)
        if value is not None:
            cfg[field] = value or None
    if resume_switch is not None:
        if _boolean(resume_switch) != bool(cfg["resume_run"]):
            raise ValueError("With --config, select full resume via resume_run/--load_run; clear it for new training")
    if args.motion_file is not None:
        raise ValueError("With --config, configure motion sources in data; do not also pass --motion_file")
    cfg = validate_experiment(cfg, path)
    generated = []
    for option, field in CLI_FIELDS.items():
        if field in {"resume_run", "checkpoint", "init_checkpoint"}:
            continue
        generated += ["--" + option, str(cfg[field])]
    generated += ["--motion_file", str(path), "--resume", str(bool(cfg["resume_run"])).lower()]
    if cfg["init_checkpoint"]:
        generated += ["--init_checkpoint", cfg["init_checkpoint"]]
    if cfg["resume_run"]:
        generated += ["--load_run", cfg["resume_run"], "--checkpoint", cfg["checkpoint"]]
    overrides = {"agent.save_interval": cfg["save_interval"], "agent.iterations_are_total": True}
    if cfg["task"].endswith("Sonic-v1"):
        overrides["env.commands.motion.pool_sampling_strategy"] = "s0_native"
        overrides.update({"env.commands.motion." + target: cfg["pool"][key]
                          for key, target in POOL_OVERRIDES.items()})
    overrides.update(cfg["overrides"])
    # Explicit Hydra arguments have final priority. They are also included in
    # the saved launch snapshot; Isaac's env/agent dump records their typed form.
    explicit = {item.split("=", 1)[0] for item in remaining if "=" in item}
    generated += [f"{key}={json.dumps(value, ensure_ascii=False, separators=(',', ':'))}"
                  for key, value in overrides.items() if key not in explicit]
    cfg["source_config"] = str(path)
    cfg["cli_overrides"] = list(argv)
    env["GMT_EXPERIMENT_CONFIG_JSON"] = json.dumps(cfg, ensure_ascii=False)
    env["GMT_AUTO_RESUME"] = "1" if cfg["auto_resume"] else "0"
    env["GMT_TRAINING_LOG_ROOT"] = cfg["log_root"]
    return [*generated, *remaining], env, cfg


if __name__ == "__main__":
    import sys
    arguments = [item for item in sys.argv[1:] if item != "--print-log-root"]
    _, _, config = expand_training_config(arguments)
    if config is None:
        raise SystemExit("--config is required")
    print(config["log_root"] if "--print-log-root" in sys.argv else json.dumps(config, ensure_ascii=False, indent=2))
