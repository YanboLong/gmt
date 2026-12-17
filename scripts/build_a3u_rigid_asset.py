#!/usr/bin/env python3
"""Patch only wrist collision geometry of the immutable legacy training USD.

Derive MJCF/URDF from the resulting USD; never mutate passive assets.
Requires the gmt_newton environment (mujoco, newton, scipy, numpy, pxr).
"""

from __future__ import annotations

import argparse
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


DEFAULT_ASSET = (
    Path(__file__).resolve().parents[1]
    / "source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description"
)


def numbers(values) -> str:
    return " ".join(format(float(value), ".17g") for value in np.asarray(values).reshape(-1))


def rpy(quaternion) -> np.ndarray:
    """MuJoCo wxyz rotation to the URDF fixed-axis XYZ convention."""
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=np.float64))
    matrix = matrix.reshape(3, 3)
    pitch = math.atan2(-matrix[2, 0], math.hypot(matrix[0, 0], matrix[1, 0]))
    if abs(math.cos(pitch)) > 1e-10:
        roll = math.atan2(matrix[2, 1], matrix[2, 2])
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    else:
        roll = math.atan2(-matrix[1, 2], matrix[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw])


def origin(parent, position, quaternion):
    ET.SubElement(parent, "origin", xyz=numbers(position), rpy=numbers(rpy(quaternion)))


def validate_source(model):
    roots = [body for body in range(1, model.nbody) if model.body_parentid[body] == 0]
    if len(roots) != 1 or model.body(roots[0]).name != "pelvis_link":
        raise ValueError("Expected one pelvis_link robot root and no scene bodies")
    if any(int(model.geom_bodyid[g]) == 0 for g in range(model.ngeom)):
        raise ValueError("Remove scene geoms from the canonical robot MJCF")
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if len(hinges) != 29 or len(free) != 1 or model.jnt_bodyid[free[0]] != roots[0]:
        raise ValueError("Expected exactly 29 active hinge joints and one floating root")
    for body in range(1, model.nbody):
        if model.body_jntnum[body] > 1:
            raise ValueError(f"Multiple joints on body {model.body(body).name}")
    for joint in hinges:
        if np.any(model.jnt_pos[joint]) or model.qpos0[model.jnt_qposadr[joint]] != 0:
            raise ValueError(f"Nonzero hinge anchor/reference needs an explicit frame adapter: {model.joint(joint).name}")
    # The current robot has one collision mask, so USD's lack of general MJCF
    # mask conversion cannot silently change its internal collision eligibility.
    masks = {(int(model.geom_contype[g]), int(model.geom_conaffinity[g]))
             for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]}
    if len(masks) != 1 or not all(a & b for a, b in masks):
        raise ValueError(f"Selective collision masks need explicit translation: {masks}")


def write_stl(path: Path, vertices, faces):
    """Binary STL stores the same float32 triangles used by MuJoCo."""
    import struct

    triangles = np.asarray(vertices, dtype=np.float32)[np.asarray(faces, dtype=np.int32)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.where(length > 0, length, 1)
    records = np.zeros(len(triangles), dtype=[('normal', '<f4', (3,)),
                                           ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    records['normal'], records['vertices'] = normals, triangles
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as stream:
        stream.write(b'A3U shared mesh'.ljust(80, b'\0'))
        stream.write(struct.pack('<I', len(records)))
        stream.write(records.tobytes())


def write_collision_meshes(model, directory: Path, body_names: dict[int, str]) -> dict[int, Path]:
    """Centered collision vertices paired with the compiled geom transforms."""
    paths = {}
    for mesh in range(model.nmesh):
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        face_start, face_count = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
        geom = int(np.flatnonzero(model.geom_dataid == mesh)[0])
        body = body_names[int(model.geom_bodyid[geom])]
        path = directory / f'{body}_collision_{mesh:03d}.stl'
        write_stl(path, model.mesh_vert[start:start + count],
                  model.mesh_face[face_start:face_start + face_count])
        paths[mesh] = path
    return paths


def add_geometry(parent, source_geom, meshes):
    # Use the authored MJCF frame with the shared STL. MuJoCo's compiled
    # geom frame already contains mesh recentering and must not be reused here.
    position = np.fromstring(source_geom.get('pos', '0 0 0'), sep=' ')
    quaternion = np.fromstring(source_geom.get('quat', '1 0 0 0'), sep=' ')
    origin(parent, position, quaternion)
    geometry = ET.SubElement(parent, 'geometry')
    kind = source_geom.get('type')
    if kind == 'mesh':
        ET.SubElement(geometry, 'mesh', filename=meshes[source_geom.get('mesh')])
    elif kind == 'cylinder':
        radius, half_length = np.fromstring(source_geom.get('size'), sep=' ')
        ET.SubElement(geometry, 'cylinder', radius=numbers(radius), length=numbers(2 * half_length))
    else:
        raise ValueError(f'Unsupported shared geometry: {kind}')


def write_xml(element, path: Path):
    ET.indent(element, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(element).write(path, encoding="utf-8", xml_declaration=True)


def build_urdf(model, rigid: Path):
    directory = rigid / "urdf"
    directory.mkdir(parents=True, exist_ok=True)
    source = ET.parse(rigid / "mjcf/a3u_29dof.xml").getroot()
    meshes = {mesh.get("name"): mesh.get("file") for mesh in source.findall("asset/mesh")}
    geoms = {geom.get("name"): geom for geom in source.findall(".//body/geom")}
    robot = ET.Element("robot", name="a3u_29dof")
    robot.append(ET.Comment("Legacy training geometry with wrist clearance repair; no additional collision exclusions."))
    # MuJoCo's URDF reader defaults to dropping visuals/fusing fixed bodies. This
    # optional extension preserves the exported frames for parity checks.
    mj = ET.SubElement(robot, "mujoco")
    ET.SubElement(mj, "compiler", discardvisual="false", fusestatic="false")
    for body in range(1, model.nbody):
        name = model.body(body).name
        link = ET.SubElement(robot, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        # Write the full tensor in link axes. This avoids relying on importers'
        # support for rotated URDF inertial origins (MuJoCo ignores that rpy).
        origin(inertial, model.body_ipos[body], [1, 0, 0, 0])
        ET.SubElement(inertial, "mass", value=numbers(model.body_mass[body]))
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.body_iquat[body])
        rotation = rotation.reshape(3, 3)
        inertia = rotation @ np.diag(model.body_inertia[body]) @ rotation.T
        ET.SubElement(inertial, "inertia", ixx=numbers(inertia[0, 0]), ixy=numbers(inertia[0, 1]),
                      ixz=numbers(inertia[0, 2]), iyy=numbers(inertia[1, 1]),
                      iyz=numbers(inertia[1, 2]), izz=numbers(inertia[2, 2]))
        for geom in range(int(model.body_geomadr[body]), int(model.body_geomadr[body] + model.body_geomnum[body])):
            geom_name = model.geom(geom).name or f"geom_{geom}"
            is_collision = bool(model.geom_contype[geom] or model.geom_conaffinity[geom])
            if is_collision:
                add_geometry(ET.SubElement(link, "collision", name=geom_name), geoms[geom_name], meshes)
            if not is_collision or model.geom_group[geom] != 3:
                visual = ET.SubElement(link, "visual", name=geom_name)
                add_geometry(visual, geoms[geom_name], meshes)
                material = ET.SubElement(visual, "material", name=f"material_{geom}")
                ET.SubElement(material, "color", rgba=numbers(model.geom_rgba[geom]))
        parent = int(model.body_parentid[body])
        if parent == 0:
            continue
        if model.body_jntnum[body]:
            jid = int(model.body_jntadr[body])
            joint = ET.SubElement(robot, "joint", name=model.joint(jid).name, type="revolute")
        else:
            jid = None
            joint = ET.SubElement(robot, "joint", name=f"{name}_fixed_joint", type="fixed")
        ET.SubElement(joint, "parent", link=model.body(parent).name)
        ET.SubElement(joint, "child", link=name)
        origin(joint, model.body_pos[body], model.body_quat[body])
        if jid is not None:
            ET.SubElement(joint, "axis", xyz=numbers(model.jnt_axis[jid]))
            effort = max(abs(model.jnt_actfrcrange[jid])) if model.jnt_actfrclimited[jid] else 1000.0
            ET.SubElement(joint, "limit", lower=numbers(model.jnt_range[jid, 0]),
                          upper=numbers(model.jnt_range[jid, 1]), effort=numbers(effort), velocity="1000")
            ET.SubElement(joint, "dynamics", damping=numbers(model.dof_damping[model.jnt_dofadr[jid]]),
                          friction=numbers(model.dof_frictionloss[model.jnt_dofadr[jid]]))
    urdf = directory / "a3u_29dof.urdf"
    write_xml(robot, urdf)
    return urdf


# The training USD is authoritative. Its dynamics, foot geometry, filters and
# visuals are copied without re-importing/rebuilding the USD from another robot.
LEGACY_SHA256 = '9ffeab3d0f68dce677b356d3279acfdc0d53250e247dab48f221c01a304424cf'
def patch_legacy_usd(rigid):
    import hashlib
    import json
    from scipy.spatial import ConvexHull
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt, Gf

    source = rigid / 'source/a3u_29dof_legacy.usd'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != LEGACY_SHA256:
        raise ValueError('Unexpected legacy training USD; refusing to patch another model')
    recipe = json.loads((rigid / 'source/wrist_clearance.json').read_text())
    if recipe['schema'] != 1 or recipe['source_sha256'] != digest:
        raise ValueError('Wrist geometry recipe does not match the immutable source')
    hand_recipe = json.loads((rigid / 'source/hand_collision.json').read_text())
    if hand_recipe['schema'] != 1 or hand_recipe['source_sha256'] != digest:
        raise ValueError('Hand geometry recipe does not match the immutable source')
    if len(recipe['collision_meshes']) != 4 or len(hand_recipe['collision_meshes']) != 2:
        raise ValueError('Expected four roll meshes and two hand meshes')
    output = rigid / 'usd/a3u_29dof.usd'
    output.parent.mkdir(parents=True, exist_ok=True)
    source_layer = Sdf.Layer.FindOrOpen(str(source))
    layer = Sdf.Layer.CreateNew(str(output)) if not output.exists() else Sdf.Layer.FindOrOpen(str(output))
    layer.TransferContent(source_layer)
    stage = Usd.Stage.Open(layer)
    cache = UsdGeom.XformCache()
    changed = []
    for entry in recipe['collision_meshes'] + hand_recipe['collision_meshes']:
        path = entry['path']
        prim = stage.GetPrimAtPath(path)
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f'Not an original collision mesh: {path}')
        body = prim
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        is_hand = entry in hand_recipe['collision_meshes']
        allowed_bodies = ('left_wrist_yaw_Link', 'right_wrist_yaw_Link') if is_hand else ('left_wrist_roll_Link', 'right_wrist_roll_Link')
        if body.GetName() != entry['body'] or body.GetName() not in allowed_bodies:
            raise ValueError(f'Unexpected editable collision body: {path}')
        if is_hand and prim.GetName() not in ('L_hand_convex', 'R_hand_convex'):
            raise ValueError(f'Hand edits must stay on the original hand hull: {path}')
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse())
        original = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        equations = ConvexHull(original).equations
        piece_paths = []
        for index, vertices in enumerate(entry['vertices']):
            vertices = np.asarray(vertices)
            if len(vertices) > 64 or np.max(vertices @ equations[:, :3].T + equations[:, 3]) > 2e-7:
                raise ValueError('A clearance piece must stay inside the original collision hull and use <=64 vertices')
            target = path if index == 0 else path + f'_clearance_{index}'
            if index:
                Sdf.CopySpec(source_layer, path, layer, target)
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(target))
            local = (vertices - transform[3, :3]) @ np.linalg.inv(transform[:3, :3])
            hull = ConvexHull(local)
            faces = hull.simplices.copy()
            for i, face in enumerate(faces):
                if np.dot(np.cross(local[face[1]] - local[face[0]], local[face[2]] - local[face[0]]), hull.equations[i, :3]) < 0:
                    faces[i] = face[[0, 2, 1]]
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
            mesh.GetFaceVertexCountsAttr().Set([3] * len(faces))
            mesh.GetFaceVertexIndicesAttr().Set(faces.ravel().tolist())
            mesh.GetExtentAttr().Set([Gf.Vec3f(*local.min(0)), Gf.Vec3f(*local.max(0))])
            mesh.GetNormalsAttr().Clear()
            piece_paths.append(target)
        changed.append(dict(path=path, piece_paths=piece_paths,
            part_names=entry.get('part_names'),
            estimated_retained_volume_fraction=entry.get('estimated_retained_fraction')))
    layer.Save()
    return output, changed


def usd_runtime_model(path):
    import newton
    from pxr import Usd
    stage = Usd.Stage.Open(str(path))
    builder = newton.ModelBuilder()
    # Native MuJoCo exports should not inherit Newton's generic 10 cm
    # proximity-query gap. This only changes the export builder default;
    # authored USD physics and training builders are not modified.
    builder.rigid_gap = 0.0
    builder.add_usd(stage, enable_self_collisions=True, load_visual_shapes=False, load_sites=False)
    model = builder.finalize(device='cpu')
    solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, use_mujoco_contacts=True)
    # Hold the owning objects until the export is finished.
    return stage, model, solver


def export_mjcf(path, rigid):
    from pxr import Usd, UsdGeom, UsdPhysics
    stage, owner, solver = usd_runtime_model(path)
    model = solver.mj_model
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    def name(raw, choices):
        matches = [n for n in choices if raw == n or raw.endswith('_'+n)]
        if len(matches) != 1:
            raise ValueError((raw, matches))
        return matches[0]
    # Newton encodes adjacent-link filtering into per-shape bit masks.
    # Native MuJoCo/URDF already filter adjacent bodies: validate that no
    # nonadjacent pair is suppressed before translating to a uniform mask.
    import itertools
    colliders = {}
    for g in range(model.ngeom):
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            colliders.setdefault(int(model.geom_bodyid[g]), []).append(g)
    for a, b in itertools.combinations(colliders, 2):
        if model.body_parentid[a] == b or model.body_parentid[b] == a:
            continue
        if not all((model.geom_contype[x] & model.geom_conaffinity[y]) or
                   (model.geom_contype[y] & model.geom_conaffinity[x])
                   for x, y in itertools.product(colliders[a], colliders[b])):
            raise ValueError('Nonadjacent legacy shape filtering needs explicit translation')
    body_names = {b:name(model.body(b).name,bodies) for b in range(1,model.nbody)}
    joint_names = {j:name(model.joint(j).name,joints) for j in range(model.njnt)
                   if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE}
    root = ET.Element('mujoco',model='a3u_29dof_legacy_wrist_geometry')
    ET.SubElement(root,'compiler',angle='radian',fusestatic='false',autolimits='true')
    ET.SubElement(root,'option',timestep='.001',gravity=numbers(model.opt.gravity))
    ET.SubElement(ET.SubElement(root,'visual'),'headlight',
                  ambient='0.3 0.3 0.3',diffuse='0.6 0.6 0.6',specular='0 0 0')
    asset = ET.SubElement(root,'asset')
    meshes = write_collision_meshes(model,rigid/'meshes',body_names)
    for i,f in meshes.items():
        ET.SubElement(asset,'mesh',name=f'collision_{i}',file='../meshes/'+f.name,maxhullvert='-1')
    world = ET.SubElement(root,'worldbody');elements={0:world}
    for b in range(1,model.nbody):
        element=ET.SubElement(elements[int(model.body_parentid[b])],'body',name=body_names[b],
            pos=numbers(model.body_pos[b]),quat=numbers(model.body_quat[b]));elements[b]=element
        ET.SubElement(element,'inertial',mass=numbers(model.body_mass[b]),pos=numbers(model.body_ipos[b]),
            quat=numbers(model.body_iquat[b]),diaginertia=numbers(model.body_inertia[b]))
        for j in range(model.body_jntadr[b],model.body_jntadr[b]+model.body_jntnum[b]):
            if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE:
                ET.SubElement(element,'freejoint',name='floating_base_joint');continue
            adr=model.jnt_dofadr[j]
            ET.SubElement(element,'joint',name=joint_names[j],type='hinge',pos=numbers(model.jnt_pos[j]),
                axis=numbers(model.jnt_axis[j]),range=numbers(model.jnt_range[j]),
                limited=str(bool(model.jnt_limited[j])).lower(),damping=numbers(model.dof_damping[adr]),
                frictionloss=numbers(model.dof_frictionloss[adr]),armature=numbers(model.dof_armature[adr]))
        for g in range(model.body_geomadr[b],model.body_geomadr[b]+model.body_geomnum[b]):
            attrs=dict(name=f'collision_{g}',pos=numbers(model.geom_pos[g]),quat=numbers(model.geom_quat[g]),
                contype='1',conaffinity='1',group='3',
                friction=numbers(model.geom_friction[g]),condim=str(model.geom_condim[g]),
                solref=numbers(model.geom_solref[g]),solimp=numbers(model.geom_solimp[g]),
                margin=numbers(model.geom_margin[g]),gap=numbers(model.geom_gap[g]),rgba=numbers(model.geom_rgba[g]))
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                attrs.update(type='mesh',mesh=f'collision_{model.geom_dataid[g]}')
            elif model.geom_type[g]==mujoco.mjtGeom.mjGEOM_CYLINDER:
                attrs.update(type='cylinder',size=numbers(model.geom_size[g,:2]))
            else:
                raise ValueError(f'Unexpected legacy collision type {model.geom_type[g]}')
            ET.SubElement(element,'geom',**attrs)
    # Export visible meshes separately, without allowing them to affect inertia
    # or collision. Body-local baked vertices preserve all fixed subparts.
    cache=UsdGeom.XformCache();mesh_dir=rigid/'meshes';visual_index=0;used_names=set()
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh) or p.HasAPI(UsdPhysics.CollisionAPI) or UsdGeom.Imageable(p).ComputeVisibility()=='invisible':continue
        body=p
        while body and not body.HasAPI(UsdPhysics.RigidBodyAPI):body=body.GetParent()
        if not body:continue
        mesh=UsdGeom.Mesh(p);T=np.asarray(cache.GetLocalToWorldTransform(p)*cache.GetLocalToWorldTransform(body).GetInverse())
        points=np.asarray(mesh.GetPointsAttr().Get())@T[:3,:3]+T[3,:3]
        counts=mesh.GetFaceVertexCountsAttr().Get();indices=mesh.GetFaceVertexIndicesAttr().Get()
        i=visual_index;visual_index+=1
        # Use part names, not numbered visual files. Keep fixed subparts separate
        # but share each STL between MJCF and URDF.
        basename=p.GetName()
        if basename in used_names:
            basename=f'{body.GetName()}_{basename}_{i}'
        used_names.add(basename)
        f=mesh_dir/f'{basename}.stl'
        start=0;faces=[]
        for count in counts:
            face=indices[start:start+count];start+=count
            faces.extend((face[0],face[k],face[k+1]) for k in range(1,count-1))
        write_stl(f,points,faces)
        ET.SubElement(asset,'mesh',name=f'visual_{i}',file='../meshes/'+f.name)
        bid=next(b for b,n in body_names.items() if n==body.GetName())
        ET.SubElement(elements[bid],'geom',name=f'visual_{i}',type='mesh',mesh=f'visual_{i}',
            contype='0',conaffinity='0',group='1',density='0',rgba='.8 .8 .8 1')
    # These are force input ports for existing sim2sim clients, not extra PD.
    actuators=ET.SubElement(root,'actuator')
    for n in joint_names.values():ET.SubElement(actuators,'motor',name=n,joint=n)
    output=rigid/'mjcf/a3u_29dof.xml';write_xml(root,output)
    result=mujoco.MjModel.from_xml_path(str(output))
    if result.nexclude:
        raise ValueError('Geometry-only fix must not introduce contact exclusions')
    colliding = {int(model.geom_bodyid[g]) for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]}
    for signature in model.exclude_signature:
        a, b = int(signature) >> 16, int(signature) & 65535
        if a in colliding and b in colliding and model.body_parentid[a] != b and model.body_parentid[b] != a:
            raise ValueError('Legacy asset has nonadjacent filters that require explicit translation')
    return result


def build(asset_dir: Path):
    import json
    rigid=asset_dir.resolve()/'rigid'
    usd,changes=patch_legacy_usd(rigid)
    # Generated mesh directories only; the immutable source and passive remain intact.
    import shutil
    for directory in ('collision','visual','compiled'):
        target=rigid/'meshes'/directory
        if target.exists():shutil.rmtree(target)
    # This directory contains only generated rigid meshes. Remove stale parts
    # when a recipe changes; the original source USD remains authoritative.
    for target in (rigid/'meshes').glob('*.stl'):
        target.unlink()
    model=export_mjcf(usd,rigid)
    validate_source(model)
    urdf=build_urdf(model,rigid)
    metadata=asset_dir/'metadata/rigid_source.json'
    metadata.write_text(json.dumps(dict(source='2026-10-26_12-33-56 and 2026-10-27_00-51-12 training USD',
        source_sha256=LEGACY_SHA256,source_path='rigid/source/a3u_29dof_legacy.usd',
        changed_collision_meshes=changes,collision_exclusions_added=0,
        export_default_gap_m=0.0,
        unchanged='All original USD properties outside four roll collision meshes and two hand collision meshes. Visuals, yaw housing, cameras, inertia, mass, COM, feet, joint limits, drives and filters remain original.'),indent=2)+'\n')
    count = sum(bool(model.geom_contype[g] or model.geom_conaffinity[g]) for g in range(model.ngeom))
    print(f'[RIGID] {model.nbody-1} bodies, {model.njnt-1} hinges, {count} colliders; local convex wrist repair')
    print(usd);print(urdf)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-dir',type=Path,default=DEFAULT_ASSET)
    args=parser.parse_args();build(args.asset_dir)


if __name__=='__main__':main()
