"""Make this repo importable when launching scripts with plain ``python``.

Isaac Lab 3.0 packaging expects ``uv run`` / an editable install. Researchers
often still run ``python scripts/...`` from a conda env that already has
``isaaclab`` but not ``whole_body_tracking``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parent

ROBOT_CANONICAL = {
    "g1": "g1",
    "a3u": "a3u",
    "a3": "a3u",
}

PHYSICS_CHOICES = ("newton_mjwarp", "isaacsim_physx", "ovphysx", "physx")


def _deployment_config() -> dict | None:
    marker = _REPO_ROOT / ".dsw-runtime.json"
    if not marker.exists():
        return None
    config = json.loads(marker.read_text())
    if not config.get("ready"):
        raise RuntimeError("DSW code sync is incomplete. Run tools/sync_dsw.sh successfully before training.")
    if not os.path.ismount(config["shared_mount"]):
        raise RuntimeError("CPFS is not mounted; refusing to save checkpoints on temporary local storage.")
    for name in ("data", "logs"):
        link = _REPO_ROOT / name
        expected = Path(config[f"{name}_dir"])
        if not link.is_symlink() or not expected.is_dir() or link.resolve() != expected.resolve():
            raise RuntimeError(f"Invalid DSW {name} link: {link}; run tools/sync_dsw.sh to check deployment.")
    return config


def acquire_training_lease():
    """Keep the returned file open for the training process's lifetime."""
    config = _deployment_config()
    if config is None:
        return None
    import fcntl

    lease = open(config["lock_path"], "a")
    try:
        fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        _deployment_config()  # Recheck after acquiring the lock.
    except BlockingIOError:
        lease.close()
        raise RuntimeError("Code sync is in progress; wait for it to finish before starting training.") from None
    except Exception:
        lease.close()
        raise
    return lease


def training_log_root(experiment_name: str) -> Path:
    """Local checkout -> local logs; deployed DSW copy -> verified CPFS link."""
    _deployment_config()
    if root := os.environ.get("GMT_TRAINING_LOG_ROOT"):
        path = Path(root)
        if not path.is_absolute():
            raise ValueError("GMT_TRAINING_LOG_ROOT must be an absolute shared-storage path")
        return path / experiment_name
    return (_REPO_ROOT / "logs" / "rsl_rl" / experiment_name).resolve()


def setup() -> Path:
    """Put local source packages on ``sys.path`` and return the repo root."""
    for src in (_REPO_ROOT / "source" / "whole_body_tracking",):
        src_str = str(src)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
    _deployment_config()
    return _REPO_ROOT


def add_legacy_headless_arg(parser: argparse.ArgumentParser) -> None:
    """Accept Lab 2.x ``--headless``. Lab 3.0 is already headless unless ``--viz kit``."""
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Deprecated. Isaac Lab 3.0 is headless unless --viz kit; this flag is ignored.",
    )


def ensure_urdf_physx_schemas() -> None:
    """Register isolated PhysX USD schemas before Isaac Lab builds SchemaRegistry.

    Kitless Newton initializes the USD SchemaRegistry without ``PhysxJointAPI``.
    The isolated URDF importer then fails at ``prim.ApplyAPI('PhysxJointAPI')``.
    Import the fallback *before* ``isaaclab_newton`` / scene spawn. After Kit
    launch this is a no-op if ``physxSchema`` is already loaded.
    """
    try:
        import isaacsim.asset.importer.utils.impl.physx_types  # noqa: F401
    except ImportError:
        pass


def _cli_requests_kit(args: argparse.Namespace) -> bool:
    """True when this process will start Isaac Sim Kit.

    ``--viz none`` is not enough: ``physics=isaacsim_physx`` and
    ``renderer=isaacsim_rtx`` still launch Kit. Importing ``pxr`` before that
    leaves Kit's USD extensions without their class wrappers.
    """
    if getattr(args, "require_kit", False):
        return True
    viz = getattr(args, "visualizer", None)
    if viz and "kit" in list(viz):
        return True
    physics = str(getattr(args, "physics", "") or "").lower()
    if physics in {"isaacsim_physx", "physx"}:
        return True
    kit_values = {
        "physics": {"isaacsim_physx", "physx"},
        "renderer": {"isaacsim_rtx", "isaac_rtx"},
    }
    for token in sys.argv[1:]:
        if "=" not in token:
            continue
        key, _, value = token.partition("=")
        key = key.rsplit(".", 1)[-1].lower()
        if value.strip().lower() in kit_values.get(key, ()):
            return True
    return False


def ensure_urdf_physx_schemas_if_kitless(args: argparse.Namespace) -> None:
    """Like :func:`ensure_urdf_physx_schemas`, but skip when Kit will start.

    ``pxr`` must not be imported before ``SimulationApp`` on any Kit launch,
    including headless PhysX (``--viz none`` with ``physics=isaacsim_physx``).
    """
    if _cli_requests_kit(args):
        return
    ensure_urdf_physx_schemas()


def add_physics_arg(parser: argparse.ArgumentParser, default: str = "newton_mjwarp") -> None:
    """Add ``--physics`` with the tracking default (Newton MJWarp)."""
    parser.add_argument(
        "--physics",
        default=default,
        choices=list(PHYSICS_CHOICES),
        help="Physics backend. Default newton_mjwarp.",
    )


def make_cli_physics_cfg(args: argparse.Namespace) -> Any:
    """Concrete physics cfg for ``launch_simulation``. Do not pass bare ``PhysicsCfg()``."""
    from isaaclab.app.sim_launcher import make_physics_cfg

    name = getattr(args, "physics", None) or "newton_mjwarp"
    return make_physics_cfg(name)


def make_kit_sim_cfg(*, dt: float, device: str | None, physics_cfg: Any) -> Any:
    """Simulation cfg for USD replay/conversion.

    Custom ``SmoothIdealPDActuatorCfg`` is not Newton-native; keep Lab actuator execution.
    """
    import isaaclab.sim as sim_utils

    return sim_utils.SimulationCfg(
        dt=dt,
        device=device,
        physics=physics_cfg,
        use_newton_actuators=False,
    )


def parse_robot(value: str) -> str:
    """Normalize CLI robot aliases (``a3`` → ``a3u``)."""
    key = value.strip().lower()
    if key not in ROBOT_CANONICAL:
        expected = ", ".join(sorted(set(ROBOT_CANONICAL)))
        raise argparse.ArgumentTypeError(f"unknown robot {value!r}; expected one of: {expected}")
    return ROBOT_CANONICAL[key]


def _assert_real_usd(path: str) -> None:
    """Fail before spawn if the USD is missing or still a Git LFS pointer."""
    usd = Path(path)
    if not usd.is_file():
        raise FileNotFoundError(f"Robot USD not found: {usd}")
    head = usd.read_bytes()[:64]
    if head.startswith(b"version https://git-lfs.github.com"):
        raise FileNotFoundError(
            f"Robot USD is a Git LFS pointer, not a real asset: {usd}\n"
            "Pull the file with `git lfs pull`, or convert locally:\n"
            "  python scripts/convert_urdf_to_usd.py --robot a3u"
        )


def cylinder_cfg(robot: str) -> Any:
    """Return the cylinder ``ArticulationCfg`` for a canonical robot name.

    Call only after ``launch_simulation`` has started Kit. Robot modules instantiate
    URDF spawners, which import ``pxr``.
    """
    if robot == "g1":
        from whole_body_tracking.robots.g1 import G1_CYLINDER_CFG

        cfg = G1_CYLINDER_CFG
    elif robot == "a3u":
        from whole_body_tracking.robots.a3u import A3U_CFG

        cfg = A3U_CFG
    else:
        raise ValueError(f"unsupported robot {robot!r}")
    _assert_real_usd(cfg.spawn.usd_path)
    return cfg


def make_replay_scene_cfg(robot: str, num_envs: int = 1, env_spacing: float = 2.0) -> Any:
    """Build the USD replay scene. Call only after Kit is running."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    robot_cfg = cylinder_cfg(robot).replace(prim_path="{ENV_REGEX_NS}/Robot")

    @configclass
    class ReplayMotionsSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
        sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=750.0,
                texture_file=(
                    f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"
                ),
            ),
        )
        robot: ArticulationCfg = robot_cfg

    return ReplayMotionsSceneCfg(num_envs=num_envs, env_spacing=env_spacing)
