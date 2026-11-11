"""Check both A3U asset entries and the versioned passive asset contract.

Run tests/test_a3u_collision_parity.py as well for articulated collision checks.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from pxr import Sdf, Usd, UsdPhysics, UsdShade, UsdUtils

asset = Path(__file__).resolve().parents[1] / 'source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive'
path = asset / 'usd/a3u_29dof_mjcf/a3u_29dof.usda'

def validate_material_bindings(stage, root, *, require_material=True):
    """Check composed targets after relocation, not just existing asset files."""
    count = 0
    for prim in Usd.PrimRange(root):
        rel = prim.GetRelationship('material:binding:physics')
        if rel:
            targets = rel.GetTargets()
            assert targets, f'Unresolved physics material binding: {prim.GetPath()}'
            for target in targets:
                assert target.HasPrefix(root.GetPath()), f'Out-of-scope physics material: {target}'
                assert stage.GetPrimAtPath(target), f'Missing physics material: {target}'
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
            if require_material or material:
                assert material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI), (
                    f'Collider has no valid physics material: {prim.GetPath()}'
                )
            count += 1
    assert count, 'No collision shapes found'
    return count


def main():
    manifest = json.loads((asset.parent / 'metadata/passive_current_files.json').read_text())
    contents = {str(file.relative_to(asset)): file.read_bytes()
                for file in sorted(asset.rglob('*')) if file.is_file()}
    files = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    assert files == manifest['files'], 'Passive file inventory or contents changed after validation'
    digest = hashlib.sha256()
    for relative in sorted(files):
        digest.update(relative.encode())
        digest.update(contents[relative])
    assert digest.hexdigest() == manifest['asset_hash'], 'Passive current asset hash changed'
    print(f'[PASSIVE] {len(files)} files match the validated waist-repair version; asset hash: {digest.hexdigest()}')
    passive_names = {f'{side}_foot_{part}_joint' for side in ('left', 'right') for part in ('forefoot', 'toe')}
    for variant in ('mujoco', 'physics', 'physx'):
        # Match the training reference boundary without authoring into the asset.
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim('/World/envs/env_0/Robot', 'Xform')
        root.GetReferences().AddReference(str(path))
        root.GetVariantSets().GetVariantSet('Physics').SetVariantSelection(variant)
        count = validate_material_bindings(stage, root)
        assert count == 66, count
        joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
        assert len(joints) == 33, len(joints)
        assert passive_names <= {p.GetName() for p in joints}
        assert not any('head' in p.GetName() for p in joints)
        if variant == 'mujoco':
            for prim in joints:
                drive = UsdPhysics.DriveAPI.Get(prim, 'angular')
                if drive:
                    # Native spring stiffness is separate from the driven PD gains.
                    assert (drive.GetStiffnessAttr().Get() or 0.0) == 0.0, prim.GetPath()
                    assert (drive.GetDampingAttr().Get() or 0.0) == 0.0, prim.GetPath()
        print(f'[USD] {variant}: 33 joints, {count} colliders with valid physics materials')
    _, _, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(path)))
    assert not unresolved, unresolved
    model = mujoco.MjModel.from_xml_path(str(asset / 'mjcf/a3u_29dof.xml'))
    assert model.nq == 40 and model.nv == 39
    for name in passive_names:
        joint = model.joint(name)
        forefoot = 'forefoot' in name
        np.testing.assert_allclose(model.jnt_stiffness[joint.id], 2396.666 if forefoot else 27.58407)
        np.testing.assert_allclose(model.dof_damping[joint.dofadr], 1.51683722 if forefoot else .0686125693)
        np.testing.assert_allclose(model.dof_armature[joint.dofadr], 1e-4 if forefoot else 3e-5)
    print(f'[ASSET] OK: 29 active + 4 passive joints, native springs, resolved USD dependencies: {path}')
    rigid = asset.parent / 'rigid'
    usd = rigid / 'usd/a3u_29dof.usd'
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim('/World/envs/env_0/Robot', 'Xform')
    root.GetReferences().AddReference(str(usd))
    # The original training USD intentionally leaves some collision shapes
    # without an authored physics material (runtime defaults apply). Preserve
    # that behavior; the strict old/new USD property test covers these bindings.
    count = validate_material_bindings(stage, root, require_material=False)
    assert count == 75, count
    joints = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
    assert len(joints) == 29, len(joints)
    layers, dependencies, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd)))
    assert not unresolved and not dependencies and len(layers) == 1, (dependencies, unresolved)
    model = mujoco.MjModel.from_xml_path(str(rigid / 'mjcf/a3u_29dof.xml'))
    assert (model.nq, model.nv, model.nu) == (36, 35, 29)
    assert model.nexclude == 0
    assert sum(bool(model.geom_contype[g] or model.geom_conaffinity[g]) for g in range(model.ngeom)) == 75
    assert np.all(model.geom_gap == 0), 'Native rigid MJCF inherited a proximity-query gap'
    urdf = ET.parse(rigid / 'urdf/a3u_29dof.urdf').getroot()
    assert len(urdf.findall("joint[@type='revolute']")) == 29
    assert len(urdf.findall('.//collision')) == 75
    for mesh in urdf.findall('.//mesh'):
        assert (rigid / 'urdf' / mesh.get('filename')).is_file(), mesh.get('filename')
    print('[RIGID] OK: 29 active joints, 75 colliders, no explicit MJCF exclusions, URDF/USD derived from legacy USD')


if __name__ == '__main__':
    main()
