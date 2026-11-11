#!/usr/bin/env python3
"""Build A3U's validated rigid asset, or convert G1 URDF with Isaac Sim Kit.

A3U delegates to the bundled builder, which patches wrist collision geometry
in the immutable legacy USD and derives matching URDF/MJCF. Generic URDF
re-import would rebuild otherwise unchanged USD properties. G1 retains:

  - floating base
  - joint drive stiffness/damping = 0 (Isaac Lab actuators own PD)
  - collision cylinders kept as cylinders (no capsule conversion)
  - collisions un-instanced so Lab can author properties

Usage::

  python scripts/convert_urdf_to_usd.py --robot a3u
  python scripts/convert_urdf_to_usd.py --robot all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "source/whole_body_tracking/whole_body_tracking/assets"

ROBOTS: dict[str, dict[str, Path]] = {
    "a3u": {
        "urdf": ASSET / "a3_ultra_description/rigid/urdf/a3u_29dof.urdf",
        "usd": ASSET / "a3_ultra_description/rigid/usd/a3u_29dof.usd",
    },
    "g1": {
        "urdf": ASSET / "unitree_description/urdf/g1/main.urdf",
        "usd": ASSET / "unitree_description/usd/g1.usd",
    },
}

ROBOT_ALIASES = {
    "all": "all",
}


def _parse_robot(value: str) -> str:
    key = value.strip().lower()
    if key in ROBOT_ALIASES:
        return ROBOT_ALIASES[key]
    if key in ROBOTS:
        return key
    expected = ", ".join(sorted(set(ROBOTS) | set(ROBOT_ALIASES)))
    raise argparse.ArgumentTypeError(f"unknown robot {value!r}; expected one of: {expected}")


def _postprocess_stage(stage) -> int:
    """Zero joint drives and uninstance collisions. Keep cylinder collision geoms."""
    from pxr import Usd, UsdPhysics

    # Disabling an outer instance reveals nested instances; repeat until all are expanded.
    while True:
        instances = [prim for prim in stage.Traverse() if prim.IsInstanceable()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    root = stage.GetDefaultPrim()
    prims = list(Usd.PrimRange(root)) if root is not None else list(stage.Traverse())
    for prim in prims:
        if prim.IsInstanceable():
            prim.SetInstanceable(False)
        for drive_name in ("angular", "linear"):
            drive = UsdPhysics.DriveAPI.Get(prim, drive_name)
            if not drive:
                continue
            type_attr = drive.GetTypeAttr()
            if type_attr is None:
                drive.CreateTypeAttr("force")
            else:
                type_attr.Set("force")
            stiff_attr = drive.GetStiffnessAttr()
            damp_attr = drive.GetDampingAttr()
            if stiff_attr is not None and stiff_attr.Get() not in (None, 0.0):
                stiff_attr.Set(0.0)
            if damp_attr is not None and damp_attr.Get() not in (None, 0.0):
                damp_attr.Set(0.0)

    n_cylinders = sum(1 for prim in stage.Traverse() if prim.GetTypeName() == "Cylinder")
    n_capsules = sum(1 for prim in stage.Traverse() if prim.GetTypeName() == "Capsule")
    if n_capsules:
        raise ValueError(f"USD still contains {n_capsules} capsule prims; keep URDF cylinders")
    return n_cylinders


def convert_one(urdf: Path, out_usd: Path) -> None:
    if urdf.resolve() == ROBOTS["a3u"]["urdf"].resolve():
        raise ValueError("A3U requires scripts/build_a3u_rigid_asset.py to preserve its legacy USD properties")
    from isaaclab.sim.converters import UrdfConverter
    from isaaclab.sim.converters.urdf_converter_cfg import UrdfConverterCfg
    from pxr import Usd

    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    out_usd.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="urdf2usd_") as scratch:
        cfg = UrdfConverterCfg(
            asset_path=str(urdf),
            usd_dir=scratch,
            force_usd_conversion=True,
            fix_base=False,
            merge_fixed_joints=True,
            self_collision=False,
            make_instanceable=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
        )
        conv = UrdfConverter(cfg)
        src = Path(conv.usd_path)
        if not src.is_file():
            raise FileNotFoundError(f"URDF converter did not write {src}")
        stage = Usd.Stage.Open(str(src))
        n_cylinders = _postprocess_stage(stage)
        stage.Flatten().Export(str(out_usd))

    size = out_usd.stat().st_size
    print(f"[OK] Wrote USD: {out_usd}", flush=True)
    print(f"[OK] Exists: {out_usd.is_file()} size={size}", flush=True)
    print(f"[OK] Kept {n_cylinders} collision cylinders; drives force/0", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert robot URDF to USD with Isaac Sim Kit.")
    parser.add_argument(
        "--robot",
        type=_parse_robot,
        default="a3u",
        help="Robot to convert (a3u, g1, all).",
    )
    args = parser.parse_args()

    names = list(ROBOTS) if args.robot == "all" else [args.robot]

    if "a3u" in names:
        subprocess.run([sys.executable, str(ROOT / "scripts/build_a3u_rigid_asset.py")], check=True)
        names.remove("a3u")
    if not names:
        return

    # SimulationApp must be created before any other Isaac Sim / pxr imports.
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        from isaacsim.core.utils.extensions import enable_extension

        enable_extension("isaacsim.asset.importer.urdf")
        for name in names:
            spec = ROBOTS[name]
            print(f"[INFO] Converting {name}: {spec['urdf']} -> {spec['usd']}", flush=True)
            convert_one(spec["urdf"], spec["usd"])
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
