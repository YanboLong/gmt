"""Check the bundled 29-active + 4-passive A3U model without a simulator job."""
from pathlib import Path

import mujoco
import numpy as np
from pxr import Sdf, Usd, UsdPhysics, UsdShade, UsdUtils

asset = Path(__file__).resolve().parents[1] / 'source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_passive_feet'
path = asset / 'usd/a3u_29dof_mjcf/a3u_29dof.usda'

def validate_material_bindings(stage, root):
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
            assert material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI), (
                f'Collider has no valid physics material: {prim.GetPath()}'
            )
            count += 1
    assert count, 'No collision shapes found'
    return count


def main():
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


if __name__ == '__main__':
    main()
