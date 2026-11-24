r"""用途：
Config resolution must not load pip USD before Kit starts.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_supermimic_config_imports.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""

import subprocess
import sys
import textwrap
from pathlib import Path


def test_all_supermimic_configs_are_safe_before_kit_launch():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                import importlib.abc
                import sys

                sys.path.insert(0, 'source/whole_body_tracking')

                class RejectEarlyUSD(importlib.abc.MetaPathFinder):
                    def find_spec(self, fullname, path=None, target=None):
                        if fullname == 'pxr' or fullname.startswith('pxr.'):
                            raise AssertionError(f'Config imported USD before Kit: {fullname}')

                sys.meta_path.insert(0, RejectEarlyUSD())
                import whole_body_tracking.tasks
                from whole_body_tracking.supermimic.protocol import TASKS
                from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets

                for task in TASKS:
                    for play in (False, True):
                        cfg, _ = resolve_env_cfg_with_presets(
                            task, play_mode=play, agent_cfg_entry_point='supermimic_cfg_entry_point'
                        )
                        cfg.validate()
                        cfg.to_dict()
                assert 'pxr' not in sys.modules
                assert 'whole_body_tracking.tasks.supermimic.depth_env' not in sys.modules
                assert 'whole_body_tracking.tasks.supermimic.terrain_importer' not in sys.modules
                assert 'whole_body_tracking.tasks.supermimic.gmt_terrain' not in sys.modules
                print('Config imports are safe before Kit')
            """),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
