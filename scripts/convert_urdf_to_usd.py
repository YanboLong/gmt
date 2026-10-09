#!/usr/bin/env python3
"""Convert robot URDF -> USD with Isaac Sim Kit, then post-process.

Isaac Lab / Newton cannot load URDF at runtime without Kit. Convert once, spawn
the USD. Matches the historical PhysX ``UrdfFileCfg`` path:

  - floating base
  - joint drive stiffness/damping = 0 (Isaac Lab actuators own PD)
  - collision cylinders replaced with capsules
  - collisions un-instanced so Lab can author properties

Usage::

  python scripts/convert_urdf_to_usd.py --robot mirax2.1
  python scripts/convert_urdf_to_usd.py --robot all
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "source/whole_body_tracking/whole_body_tracking/assets"

ROBOTS: dict[str, dict[str, Path]] = {
    "g1": {
        "urdf": ASSET / "unitree_description/urdf/g1/main.urdf",
        "usd": ASSET / "unitree_description/usd/g1.usd",
    },
    "mirax2": {
        "urdf": ASSET / "mirax_description/mirax2/urdf/mirax2.urdf",
        "usd": ASSET / "mirax_description/mirax2/usd/mirax2.usd",
    },
    "mirax2_1": {
        "urdf": ASSET / "mirax_description/mirax2.1/urdf/mirax2.1.urdf",
        "usd": ASSET / "mirax_description/mirax2.1/usd/mirax2_1.usd",
    },
    "mirax3": {
        "urdf": ASSET / "mirax_description/mirax3/mirax3.urdf",
        "usd": ASSET / "mirax_description/mirax3/usd/mirax3.usd",
    },
    "mirox1": {
        "urdf": ASSET / "mirox1/urdf/mirox1.urdf",
        "usd": ASSET / "mirox1/usd/mirox1.usd",
    },
}

ROBOT_ALIASES = {
    "mirax2.1": "mirax2_1",
    "mirax2_1": "mirax2_1",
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
    """Zero joint drives, uninstance collisions, replace cylinders with capsules."""
    from pxr import Usd, UsdGeom, UsdPhysics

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

    n_capsules = 0
    for prim in list(stage.Traverse()):
        if prim.GetTypeName() != "Cylinder":
            continue
        cyl = UsdGeom.Cylinder(prim)
        radius = cyl.GetRadiusAttr().Get()
        height = cyl.GetHeightAttr().Get()
        axis = cyl.GetAxisAttr().Get()
        prim.SetTypeName("Capsule")
        cap = UsdGeom.Capsule(prim)
        if radius is not None:
            cap.CreateRadiusAttr(radius)
        if height is not None:
            cap.CreateHeightAttr(height)
        if axis is not None:
            cap.CreateAxisAttr(axis)
        n_capsules += 1
    return n_capsules


def convert_one(urdf: Path, out_usd: Path) -> None:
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
        n_capsules = _postprocess_stage(stage)
        stage.Export(str(out_usd))

    size = out_usd.stat().st_size
    print(f"[OK] Wrote USD: {out_usd}", flush=True)
    print(f"[OK] Exists: {out_usd.is_file()} size={size}", flush=True)
    print(f"[OK] Replaced {n_capsules} collision cylinders with capsules; drives force/0", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert robot URDF to USD with Isaac Sim Kit.")
    parser.add_argument(
        "--robot",
        type=_parse_robot,
        default="mirax2_1",
        help="Robot to convert (g1, mirax2, mirax2.1, mirax3, mirox1, all).",
    )
    args = parser.parse_args()

    names = list(ROBOTS) if args.robot == "all" else [args.robot]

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
