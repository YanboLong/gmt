#!/usr/bin/env python3
"""Synchronize passive pelvis/torso collision geometry with the rigid A3U.

Only two collision shapes and their now-unneeded pelvis/torso exclusion change.
No re-import/regeneration of the passive robot, no mass/inertia recalculation.
USD edits are top-layer overrides shared by every Physics variant. Historical
collider paths are retained so existing per-shape physics overrides still bind.
"""
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom, Gf, Vt, Sdf

ASSET = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description'

def fmt(values):return ' '.join(format(float(x),'.17g') for x in values)


def replace_xml_element(text, tag, name, replacement):
    pattern = rf'<{tag}\b[^>]*\bname="{re.escape(name)}"[^>]*(?:/>|>[\s\S]*?</{tag}>)'
    text, count = re.subn(pattern, lambda _: replacement, text)
    if count != 1:raise ValueError(f'Expected one {tag}/{name}, got {count}')
    return text


def main():
    rigid = mujoco.MjModel.from_xml_path(str(ASSET/'rigid/mjcf/a3u_29dof.xml'))
    passive = ASSET/'passive'
    pelvis = [g for g in range(rigid.ngeom) if rigid.geom_bodyid[g]==rigid.body('pelvis_link').id and rigid.geom_contype[g]]
    assert len(pelvis)==1
    pelvis = pelvis[0]
    assert rigid.geom_type[pelvis]==mujoco.mjtGeom.mjGEOM_CYLINDER
    torso = [g for g in range(rigid.ngeom) if rigid.geom_bodyid[g]==rigid.body('torso_Link').id and rigid.geom_contype[g] and .1<rigid.geom_pos[g,2]<.2 and rigid.geom_rbound[g]>.2]
    assert len(torso)==1
    torso = torso[0];mesh = rigid.geom_dataid[torso]
    start,count = rigid.mesh_vertadr[mesh],rigid.mesh_vertnum[mesh]
    rotation = np.empty(9);mujoco.mju_quat2Mat(rotation,rigid.geom_quat[torso])
    points = rigid.mesh_vert[start:start+count] @ rotation.reshape(3,3).T + rigid.geom_pos[torso]
    hull=ConvexHull(points);faces=hull.simplices.copy()
    for i,face in enumerate(faces):
        if np.dot(np.cross(points[face[1]]-points[face[0]],points[face[2]]-points[face[0]]),hull.equations[i,:3])<0:
            faces[i]=face[[0,2,1]]
    meshname='torso_rigid_waist'
    (passive/f'meshes/{meshname}.obj').write_text('# Rigid torso collision hull in torso_Link coordinates\n'+
        ''.join('v '+fmt(p)+'\n' for p in points)+''.join('f '+ ' '.join(str(int(i)+1) for i in f)+'\n' for f in faces))
    pos=rigid.geom_pos[pelvis];quat=rigid.geom_quat[pelvis];radius,half=rigid.geom_size[pelvis,:2]
    assert np.allclose(quat,[2**-.5,2**-.5,0,0])
    urdf=passive/'urdf/model.urdf';text=urdf.read_text()
    text=replace_xml_element(text,'collision','pelvis_sparse_contained_sphere',f'''<collision name="pelvis_sparse_contained_sphere">
      <origin xyz="{fmt(pos)}" rpy="{fmt([np.pi/2,0,0])}" />
      <geometry><cylinder radius="{radius:.17g}" length="{2*half:.17g}" /></geometry>
    </collision>''')
    text=replace_xml_element(text,'collision','torso_Link_collision_v6_00',f'''<collision name="torso_Link_collision_v6_00">
      <origin xyz="0 0 0" rpy="0 0 0" />
      <geometry><mesh filename="{meshname}.obj" /></geometry>
    </collision>''')
    text=re.sub(r'\s*<exclude body1="pelvis_link" body2="torso_Link"\s*/>', '', text)
    urdf.write_text(text)
    mjcf=passive/'mjcf/a3u_29dof.xml';text=mjcf.read_text()
    # Preserve every existing contact parameter; only geometry is replaced.
    tree=ET.fromstring(text)
    for name,attrs in [('pelvis_sparse_contained_sphere',dict(type='cylinder',pos=fmt(pos),quat=fmt(quat),size=fmt([radius,half]))),
                       ('torso_Link_collision_v6_00',dict(type='mesh',mesh=meshname,pos='0 0 0',quat='1 0 0 0'))]:
        element=tree.find(f'.//geom[@name="{name}"]')
        assert element is not None
        for key in ['type','pos','quat','size','mesh','euler','axisangle','xyaxes','zaxis']:element.attrib.pop(key,None)
        element.attrib.update(attrs)
        text=replace_xml_element(text,'geom',name,ET.tostring(element,encoding='unicode').strip())
    if tree.find(f'asset/mesh[@name="{meshname}"]') is None:
        text=text.replace('</asset>',f'  <mesh name="{meshname}" file="../meshes/{meshname}.obj" maxhullvert="-1" />\n  </asset>',1)
    text=re.sub(r'\s*<exclude body1="pelvis_link" body2="torso_Link"\s*/>', '',text)
    mjcf.write_text(text)
    usd=passive/'usd/a3u_29dof_mjcf/a3u_29dof.usda';stage=Usd.Stage.Open(str(usd));root=stage.GetDefaultPrim().GetPath()
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        stage.GetDefaultPrim().GetVariantSets().GetVariantSet('Physics').SetVariantSelection('mujoco')
    pelvis_body=root.AppendPath('Geometry/pelvis_link')
    torso_body=pelvis_body.AppendPath('waist_yaw_Link/waist_roll_Link/torso_Link')
    cylinder=UsdGeom.Cylinder.Define(stage,pelvis_body.AppendChild('pelvis_sparse_contained_sphere'))
    cylinder.CreateRadiusAttr(float(radius));cylinder.CreateHeightAttr(float(2*half));cylinder.CreateAxisAttr('Z')
    cylinder.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pos))
    cylinder.GetPrim().GetAttribute('xformOp:orient').Set(Gf.Quatf(float(quat[0]),Gf.Vec3f(*quat[1:])))
    cylinder.CreateExtentAttr([Gf.Vec3f(-radius,-radius,-half),Gf.Vec3f(radius,radius,half)])
    meshprim=stage.GetPrimAtPath(torso_body.AppendPath('torso_Link_collision_v6_00/torso_Link_collision_v6_00'))
    assert meshprim.IsA(UsdGeom.Mesh)
    cache=UsdGeom.XformCache();t=np.asarray(cache.GetLocalToWorldTransform(meshprim)*cache.GetLocalToWorldTransform(stage.GetPrimAtPath(torso_body)).GetInverse())
    local=(points-t[3,:3])@np.linalg.inv(t[:3,:3]);mesh=UsdGeom.Mesh(meshprim)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3]*len(faces));mesh.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    mesh.CreateExtentAttr([Gf.Vec3f(*local.min(0)),Gf.Vec3f(*local.max(0))]);mesh.CreateNormalsAttr().Block()
    rel=stage.GetPrimAtPath(pelvis_body).GetRelationship('physics:filteredPairs')
    targets=rel.GetTargets();rel.SetTargets([p for p in targets if p!=torso_body])
    stage.GetRootLayer().Save()
    report=dict(changed_bodies=['pelvis_link','torso_Link'],cylinder=dict(pos_m=pos.tolist(),quat_wxyz=quat.tolist(),radius_m=float(radius),length_m=float(2*half)),
        torso_vertices=len(points),torso_faces=len(faces),removed_filter=['pelvis_link','torso_Link'],
        retained_legacy_collider_path='pelvis_sparse_contained_sphere now has Cylinder type; path retained for variant physics bindings',
        source='rigid/mjcf/a3u_29dof.xml')
    (ASSET/'metadata/passive_waist_geometry.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
