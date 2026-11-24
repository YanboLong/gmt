r"""用途：
Passive waist uses rigid geometry without a pelvis/torso exclusion.

使用方式（仓库根目录，激活 Python 3.12 GMT 环境并安装 pytest）：
    PYTHONPATH="$PWD/source/whole_body_tracking${PYTHONPATH:+:$PYTHONPATH}" \
        python -m pytest -q tests/test_a3u_passive_waist.py

参数说明：
    -q：精简输出；-s：显示调试输出；-k 表达式：筛选测试名称；
    --collect-only：仅列出用例，不执行。可用 文件路径::测试名 精确选择一个用例。
    PYTHONPATH：优先导入本仓库源码，避免导入其他 GMT checkout。
    本文件无专用命令行参数；测试中的固定输入、随机种子和阈值由用例定义。
"""
from pathlib import Path
import itertools
import unittest
import mujoco
import numpy as np

ASSET=Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description'
NAMES=('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')


def name_id(model,name,kind='body'):
    lookup=getattr(model,kind);count=model.nbody if kind=='body' else model.njnt
    ids=[i for i in range(count) if lookup(i).name==name or lookup(i).name.endswith('_'+name)]
    assert len(ids)==1,(name,ids)
    return ids[0]


def load_models():
    from pxr import Usd
    import newton
    spec=mujoco.MjSpec.from_file(str(ASSET/'passive/urdf/model.urdf'))
    spec.body('pelvis_link').add_freejoint(name='inspection_root')
    urdf=spec.compile()
    mjcf=mujoco.MjModel.from_xml_path(str(ASSET/'passive/mjcf/a3u_29dof.xml'))
    stage=Usd.Stage.CreateInMemory();root=stage.DefinePrim('/World/Robot','Xform')
    root.GetReferences().AddReference(str(ASSET/'passive/usd/a3u_29dof_mjcf/a3u_29dof.usda'))
    root.GetVariantSets().GetVariantSet('Physics').SetVariantSelection('mujoco')
    builder=newton.ModelBuilder();builder.add_usd(stage,enable_self_collisions=True,load_visual_shapes=False,load_sites=False)
    owner=builder.finalize(device='cpu');solver=newton.solvers.SolverMuJoCo(owner,use_mujoco_cpu=True,use_mujoco_contacts=True)
    return {'urdf':urdf,'mjcf':mjcf,'usd':solver.mj_model},(stage,owner,solver)


def waist_geoms(model):
    pelvis=name_id(model,'pelvis_link');torso=name_id(model,'torso_Link')
    col=(model.geom_contype!=0)|(model.geom_conaffinity!=0)
    a=np.flatnonzero((model.geom_bodyid==pelvis)&col)
    b=np.flatnonzero((model.geom_bodyid==torso)&col&(model.geom_rbound>.2))
    assert len(a)==len(b)==1
    return [int(a[0]),int(b[0])]


def local_support(model,g,directions):
    rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,model.geom_quat[g]);local=directions@rotation.reshape(3,3)
    if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_CYLINDER:
        radius,half=model.geom_size[g,:2]
        return half*np.abs(local[:,2])+radius*np.linalg.norm(local[:,:2],axis=1)+directions@model.geom_pos[g]
    mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
    return (model.mesh_vert[start:start+count]@local.T).max(0)+directions@model.geom_pos[g]


class PassiveWaistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models,cls.owners=load_models()
        cls.rigid=mujoco.MjModel.from_xml_path(str(ASSET/'rigid/mjcf/a3u_29dof.xml'))

    def test_shapes_match_rigid_body_local_geometry(self):
        rng=np.random.default_rng(207);directions=np.r_[np.eye(3),-np.eye(3),rng.normal(size=(250,3))]
        directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        original=waist_geoms(self.rigid)
        for label,m in self.models.items():
            for a,b in zip(original,waist_geoms(m),strict=True):
                self.assertEqual(m.geom_type[b],self.rigid.geom_type[a])
                np.testing.assert_allclose(local_support(m,b,directions),local_support(self.rigid,a,directions),atol=2e-6,rtol=0,err_msg=label)

    def test_collision_enabled_across_waist_limits(self):
        for label,m in self.models.items():
            # Avoid the previously observed Newton CPU cached BVH misses.
            m.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
            d=mujoco.MjData(m);a,b=waist_geoms(m);bodies=sorted(map(int,m.geom_bodyid[[a,b]]))
            self.assertNotIn((bodies[0]<<16)|bodies[1],m.exclude_signature)
            self.assertTrue((m.geom_contype[a]&m.geom_conaffinity[b]) or (m.geom_contype[b]&m.geom_conaffinity[a]))
            joints=[name_id(m,n,'joint') for n in NAMES]
            for q in itertools.product(*[np.linspace(*m.jnt_range[j],9) for j in joints]):
                d.qpos[m.jnt_qposadr[joints]]=q;mujoco.mj_fwdPosition(m,d)
                bad=[float(c.dist) for c in d.contact if set(map(int,c.geom))=={a,b} and c.dist < -1e-6]
                self.assertFalse(bad,f'{label} {q}: {bad}')
