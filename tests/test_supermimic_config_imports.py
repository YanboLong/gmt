"""Config resolution must not load pip USD before Kit starts."""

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
                from whole_body_tracking.utils.helpers import resolve_env_cfg_with_presets

                for scene in ('Flat', 'Terrain'):
                    for suffix in ('', '-gmt'):
                        for play in (False, True):
                            task = f'Tracking-{scene}-A3U-SuperMimic{suffix}-v0'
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
