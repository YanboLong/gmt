"""Isaac Lab 3.0 physics / renderer presets for motion-tracking tasks."""

from copy import deepcopy

from isaaclab_newton.physics import (
    KaminoPADMMSolverCfg,
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.renderers import IsaacRtxRendererCfg

from isaaclab.physics import PhysxAutoCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils import PresetCfg
from isaaclab_tasks.utils.presets import MultiBackendRendererCfg


@configclass
class TrackingPhysicsCfg(PresetCfg):
    """Backend presets for whole-body tracking.

    Default is Newton MJWarp. Switch Isaac Sim PhysX with ``physics=isaacsim_physx``.
    """

    isaacsim_physx = PhysxCfg(
        gpu_max_rigid_patch_count=10 * 2**15,
        gpu_collision_stack_size=2**26,
    )
    ovphysx = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    physx = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=300,
            nconmax=300,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=2,
        debug_mode=False,
        # ke=1.6e5 时几厘米的插入就会在一个物理步里变成向上的大速度。
        # 4e4 仍能托住体重，残余重叠不会把刚体弹到天上。
        default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=40000.0, kd=1100.0),
    )
    newton_kamino = NewtonCfg(solver_cfg=KaminoPADMMSolverCfg(max_contacts_per_world=64))
    default = newton_mjwarp


def a3u_passive_physics():
    """Native foot springs use 1 ms integration and MuJoCo contacts."""
    physics = deepcopy(TrackingPhysicsCfg().newton_mjwarp)
    physics.solver_cfg.class_type = "whole_body_tracking.supermimic.gmt_physics:NewtonGmtMJWarpManager"
    physics.class_type = physics.solver_cfg.class_type
    physics.solver_cfg.use_mujoco_contacts = True
    physics.solver_cfg.njmax = 1024
    physics.collision_cfg = None
    physics.num_substeps = 1
    return physics


@configclass
class A3UPhysicsCfg(TrackingPhysicsCfg):
    newton_mjwarp = a3u_passive_physics()
    default = newton_mjwarp


def validate_a3u_physics(cfg):
    """Fail before scene construction if a preset drops the native spring solver."""
    physics = cfg.sim.physics
    if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MJWarpSolverCfg):
        raise ValueError("Passive A3U tasks require Newton MuJoCo-Warp for native foot springs")
    if (not physics.solver_cfg.use_mujoco_contacts or physics.collision_cfg is not None
            or physics.num_substeps != 1 or physics.solver_cfg.njmax < 1024
            or abs(cfg.sim.dt - .001) > 1e-10 or cfg.decimation != 20):
        raise ValueError("Passive A3U tasks require MuJoCo contacts, njmax >= 1024, "
                         "num_substeps=1, sim.dt=0.001 and decimation=20")


@configclass
class TrackingRendererCfg(MultiBackendRendererCfg):
    """Camera renderer presets. Default is Newton Warp renderer."""

    default: NewtonWarpRendererCfg = NewtonWarpRendererCfg()
    newton_renderer: NewtonWarpRendererCfg = NewtonWarpRendererCfg()
    isaacsim_rtx: IsaacRtxRendererCfg = IsaacRtxRendererCfg()
