"""用途：验证实验 YAML 到训练参数的转换、覆盖优先级和无模拟器预检。

使用：python -m pytest -q tests/test_training_config.py。
参数：-q 精简输出，-k 选择用例，-s 显示输出。tmp_path 是隔离的临时配置目录。
不访问远端、GPU、正式数据或日志；仅启动无 torch/Isaac 导入的配置打印子进程。
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gmt_training_config_test", ROOT / "scripts/_training_config.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def config(tmp_path, **values):
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump({"data": {"index": "shared.json", "datasets": [{"path": "v1", "weight": 1}]}, **values}))
    return str(path)


def test_yaml_describes_experiment_and_env_cli_override_it(tmp_path):
    path = config(tmp_path, num_envs=32, logger="swanlab", max_iterations=123, save_interval=7,
                  pool={"interval_iterations": 11}, overrides={"agent.algorithm.learning_rate": 0.00001})
    args, env, cfg = module.expand_training_config(["--config", path, "--num_envs", "256", "--viz", "none"],
                                                  {"GMT_NUM_ENVS": "128", "GMT_POOL_INTERVAL_ITERATIONS": "13"})
    assert args[args.index("--num_envs") + 1] == "256"
    assert args[args.index("--logger") + 1] == "swanlab"
    assert "env.commands.motion.pool_interval_iterations=13" in args
    assert "agent.save_interval=7" in args and "agent.iterations_are_total=true" in args
    assert "agent.algorithm.learning_rate=1e-05" in args
    assert cfg["num_envs"] == json.loads(env["GMT_EXPERIMENT_CONFIG_JSON"])["num_envs"] == 256
    assert cfg["max_iterations"] == 123 and env["GMT_AUTO_RESUME"] == "1"


def test_initialization_paths_resolve_relative_to_yaml_and_resume_is_distinct(tmp_path):
    path = config(tmp_path, init_checkpoint="models/model_79000")
    args, _, cfg = module.expand_training_config(["--config", path], {})
    assert cfg["init_checkpoint"] == str(tmp_path / "models/model_79000")
    assert args[args.index("--resume") + 1] == "false"
    with pytest.raises(ValueError, match="mutually exclusive"):
        module.expand_training_config(["--config", path], {"GMT_RESUME_RUN": "old-run"})
    args, _, cfg = module.expand_training_config(["--config", path], {
        "GMT_INIT_CHECKPOINT": "", "GMT_RESUME_RUN": "old-run", "GMT_CHECKPOINT": "model_79000"})
    assert "--init_checkpoint" not in args and args[args.index("--resume") + 1] == "true"
    assert cfg["checkpoint"] == "model_79000"


@pytest.mark.parametrize("change", [
    {"num_envs": 0}, {"num_envs": True}, {"max_iterations": 1.5}, {"auto_resume": "maybe"},
    {"logger": "invalid"}, {"pool": {"unknown": 1}}, {"pool": {"interval_iterations": 0}},
    {"pool": {"load_stagger_seconds": float("nan")}}, {"run_name": "../escape"},
    {"resume_run": "../old-run"}, {"checkpoint": "model_1"}, {"typo": 5},
    {"overrides": {"agent.seed": 7}}, {"data": None},
])
def test_bad_values_fail_before_training(tmp_path, change):
    with pytest.raises((ValueError, TypeError)):
        module.expand_training_config(["--config", config(tmp_path, **change)], {})


def test_v0_does_not_receive_pool_parameters(tmp_path):
    args, _, _ = module.expand_training_config(["--config", config(tmp_path, task="Tracking-Flat-A3U-Sonic-v0")], {})
    assert not any("pool_interval" in item or "pool_sampling_strategy" in item for item in args)


def test_hydra_cli_override_is_not_duplicated(tmp_path):
    args, _, _ = module.expand_training_config(["--config", config(tmp_path,
        overrides={"agent.algorithm.learning_rate": 0.00001}), "agent.algorithm.learning_rate=0.00003"], {})
    assert [item for item in args if item.startswith("agent.algorithm.learning_rate=")] == ["agent.algorithm.learning_rate=0.00003"]


def test_managed_hydra_cli_updates_effective_fields_before_flags_are_generated(tmp_path):
    args, _, cfg = module.expand_training_config(["--config", config(tmp_path), "agent.seed=7",
        "env.scene.num_envs=128", "agent.run_name=other", "env.commands.motion.pool_interval_iterations=2"], {})
    assert args[args.index("--seed") + 1] == "7" and cfg["seed"] == 7
    assert args[args.index("--num_envs") + 1] == "128" and cfg["num_envs"] == 128
    assert args[args.index("--run_name") + 1] == cfg["run_name"] == "other"
    assert cfg["pool"]["interval_iterations"] == 2
    assert "env.commands.motion.pool_interval_iterations=2" in args
    with pytest.raises(ValueError, match="managed"):
        module.expand_training_config(["--config", config(tmp_path), "agent.iterations_are_total=false"], {})


@pytest.mark.parametrize("logger", ["wandb", "neptune", "swanlab"])
def test_cloud_logger_project_cannot_be_overwritten_by_generated_default(tmp_path, logger):
    path = config(tmp_path, logger=logger)
    args, _, cfg = module.expand_training_config(["--config", path, f"agent.{logger}_project=custom"], {})
    assert args[args.index("--log_project_name") + 1] == cfg["log_project_name"] == "custom"
    with pytest.raises(ValueError, match="dedicated"):
        module.expand_training_config(["--config", config(tmp_path,
            overrides={f"agent.{logger}_project": "custom"})], {})


def test_print_config_never_imports_simulator_or_torch(tmp_path):
    import os
    env = {key: value for key, value in os.environ.items() if not key.startswith("GMT_")}
    result = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--config",
                             config(tmp_path, run_name="test name"), "--print-config"],
                            env=env, check=True, text=True, capture_output=True)
    assert json.loads(result.stdout)["run_name"] == "test name"
    assert "Warp" not in result.stdout and not result.stderr


def test_existing_cli_without_yaml_is_unchanged():
    args = ["--task", "Tracking-Flat-A3U-Sonic-v0", "--num_envs", "32"]
    assert module.expand_training_config(args, {}) == (args, {}, None)


def test_generated_hydra_fields_are_accepted_by_real_v1_configuration(tmp_path):
    from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets
    args, _, _ = module.expand_training_config(["--config", config(tmp_path, save_interval=7,
        pool={"interval_iterations": 13})], {})
    overrides = [value for value in args if value.startswith(("agent.", "env."))]
    env, agent = resolve_env_cfg_with_presets("Tracking-Flat-A3U-Sonic-v1", overrides)
    assert agent.save_interval == 7 and agent.iterations_are_total
    assert env.commands.motion.pool_interval_iterations == 13
    assert env.commands.motion.pool_sampling_strategy == "s0_native"


def test_manual_resume_with_yaml_stops_at_total_target(monkeypatch):
    from test_nonfinite_rollout_recovery import _runner, _Environment
    monkeypatch.setenv("GMT_AUTO_RESUME", "0")
    env = _Environment(); env.bad_steps.clear()
    runner = _runner(env)
    runner.current_learning_iteration = 3
    runner.cfg["iterations_are_total"] = True
    runner.learn(5)
    assert runner.alg.updates == 2 and env.steps == 4


def test_dlc_config_does_not_get_shadowed_by_default_task():
    spec = importlib.util.spec_from_file_location("gmt_dlc_config_test", ROOT / "scripts/train_dlc.py")
    launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
    _, _, command, _ = launcher.launch_spec(["--", "--config", "my experiment.yaml"], {})
    assert "--task" not in command and "my experiment.yaml" in command
