r"""用途：
Verify explicit backend selection without starting a server or training.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_tensorboard_launch_script.py

参数说明：
    launcher：测试提供的假 Python/临时脚本启动器，捕获参数而不启动训练或生产服务。
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    threads：无效的 Rust 线程数配置，验证启动前拒绝。由 pytest 自动枚举，不是 CLI 参数。
    tmp_path：pytest 为每个用例创建并隔离的临时目录；无需命令行传入。
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy2(ROOT / "dlc_scripts/tensorboard_580.sh", scripts)
    python = tmp_path / "record_python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json,os,sys\n"
        "from pathlib import Path\n"
        "Path(os.environ['GMT_TEST_OUTPUT']).write_text(json.dumps({"
        "'args':sys.argv[1:],'binary':os.environ.get('TENSORBOARD_DATA_SERVER_BINARY'),"
        "'reload_threads':os.environ.get('RAYON_NUM_THREADS')}))\n"
    )
    python.chmod(0o700)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("GMT_") and key not in
           ("TENSORBOARD_DATA_SERVER_BINARY", "RAYON_NUM_THREADS")}
    output = tmp_path / "args.json"
    env.update(GMT_TB_PYTHON=str(python), GMT_TEST_OUTPUT=str(output))
    return scripts, env, output


def run_launcher(launcher, overrides=None):
    scripts, env, output = launcher
    env = dict(env, **(overrides or {}))
    result = subprocess.run(["bash", str(scripts / "tensorboard_580.sh")],
                            env=env, text=True, capture_output=True)
    return result, json.loads(output.read_text()) if output.exists() else None


def test_fast_backend_requires_patched_binary_instead_of_stock_fallback(launcher):
    result, recorded = run_launcher(launcher)
    assert result.returncode == 1
    assert "Missing patched TensorBoard data server" in result.stderr
    assert recorded is None


def test_default_binary_selects_fast_backend_and_full_crc(launcher):
    scripts, _, _ = launcher
    binary = scripts / "_tensorboard_fast/rustboard"
    binary.parent.mkdir()
    binary.touch(mode=0o700)
    result, recorded = run_launcher(launcher)
    assert result.returncode == 0
    assert recorded["binary"] == str(binary)
    assert recorded["reload_threads"] == "4"
    assert recorded["args"][:2] == ["-m", "tensorboard.main"]
    assert "--load_fast=true" in recorded["args"]
    assert "--extra_data_server_flags=--checksum" in recorded["args"]
    assert recorded["args"][recorded["args"].index("--port") + 1] == "6007"


def test_binary_logdir_and_port_overrides_are_used(launcher, tmp_path):
    binary = tmp_path / "custom-rustboard"
    binary.touch(mode=0o700)
    result, recorded = run_launcher(launcher, {
        "GMT_TB_DATA_SERVER_BINARY": str(binary),
        "GMT_TB_PORT": "6017", "GMT_TB_LOGDIR": "/tmp/a log path",
        "TENSORBOARD_DATA_SERVER_BINARY": "/unpatched/server",
        "GMT_TB_RELOAD_THREADS": "2", "RAYON_NUM_THREADS": "99",
    })
    assert result.returncode == 0
    assert recorded["binary"] == str(binary)
    assert recorded["reload_threads"] == "2"
    args = recorded["args"]
    assert args[args.index("--port") + 1] == "6017"
    assert args[args.index("--logdir") + 1] == "/tmp/a log path"


def test_explicit_python_fallback_works_without_rust_binary(launcher):
    result, recorded = run_launcher(launcher, {
        "GMT_TB_LOAD_FAST": "false", "GMT_TB_RELOAD_THREADS": "invalid",
        "RAYON_NUM_THREADS": "3",
    })
    assert result.returncode == 0
    assert recorded["args"][0].endswith("/tensorboard_cpfs.py")
    assert "--load_fast=false" in recorded["args"]
    assert "--extra_data_server_flags=--checksum" not in recorded["args"]
    assert recorded["reload_threads"] == "3"


def test_invalid_backend_setting_fails_without_launching(launcher):
    result, recorded = run_launcher(launcher, {"GMT_TB_LOAD_FAST": "auto"})
    assert result.returncode == 2
    assert "must be true or false" in result.stderr
    assert recorded is None


@pytest.mark.parametrize("threads", ["0", "-1", "1.5", "auto"])
def test_invalid_reload_thread_count_fails_without_launching(launcher, threads):
    result, recorded = run_launcher(launcher, {"GMT_TB_RELOAD_THREADS": threads})
    assert result.returncode == 2
    assert "GMT_TB_RELOAD_THREADS must be a positive integer" in result.stderr
    assert recorded is None
