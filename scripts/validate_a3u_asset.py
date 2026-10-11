"""Check the portable A3U training USD without starting a simulation."""
from pathlib import Path
from pxr import Sdf, Usd, UsdPhysics, UsdUtils

path = Path(__file__).resolve().parents[1] / 'source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/usd/a3u_29dof.usd'
stage = Usd.Stage.Open(str(path))
assert stage is not None, path
joints = [p for p in stage.Traverse() if p.GetTypeName() == 'PhysicsRevoluteJoint']
assert len(joints) == 29, len(joints)
assert not any(p.GetName().startswith(('L_', 'R_')) or 'head' in p.GetName() for p in joints)
for p in joints:
    drive = UsdPhysics.DriveAPI.Get(p, 'angular')
    assert drive, f'Missing angular drive: {p.GetPath()}'
    assert drive.GetStiffnessAttr().Get() == 0.0, p.GetPath()
    assert drive.GetDampingAttr().Get() == 0.0, p.GetPath()
assert not any(p.IsInstanceable() for p in stage.Traverse())
assert not any(p.GetTypeName() == 'Capsule' for p in stage.Traverse()), 'Keep URDF cylinders; no capsules'
self_cols = [
    p.GetAttribute('newton:selfCollisionEnabled').Get()
    for p in stage.Traverse()
    if p.GetAttribute('newton:selfCollisionEnabled').HasAuthoredValue()
]
assert self_cols and all(self_cols), 'A3U training USD must enable self-collision'
layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
assert not unresolved, unresolved
assert len(layers) == 1 and not assets, 'Training USD must be self-contained'
print(f'[ASSET] OK: 29 active joints, zero drives, cylinders only, self-collision on: {path}')
