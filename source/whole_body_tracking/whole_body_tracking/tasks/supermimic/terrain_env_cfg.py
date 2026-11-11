"""A3U one-stage depth/terrain scene using the real torso D415 CAD mount."""

from dataclasses import asdict, fields
from functools import lru_cache
from math import isclose
from pathlib import Path

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.sensors import RayCasterCameraCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from whole_body_tracking.assets import A3U_PASSIVE_USD
from whole_body_tracking.supermimic.mdp.depth_camera import DepthCameraCfg
from whole_body_tracking.supermimic.mdp.terrain import stepped_tile_mesh
from whole_body_tracking.tasks.tracking.a3u_tracking_env_cfg import A3USceneCfg

from . import terrain_mdp
from .env_cfg import A3USuperMimicEnvCfg, CommandsCfg, ObservationsCfg, TerminationsCfg
from .terrain_command import TerrainMotionCommandCfg


def generate_supermimic_tile(difficulty, cfg):
    height = cfg.step_height_range[0] + difficulty * (cfg.step_height_range[1] - cfg.step_height_range[0])
    # The generator adds seed/difficulty before calling this function, including
    # when caching is enabled. No global NumPy RNG state is consumed.
    seed = int(getattr(cfg, "seed", 0) or 0) + round(float(difficulty) * 1_000_000)
    mesh, origin = stepped_tile_mesh(cfg.kind, cfg.size, cfg.step_width, height, cfg.platform_width, seed)
    return [mesh], origin


@configclass
class SuperMimicTileCfg(SubTerrainBaseCfg):
    function = generate_supermimic_tile
    # Vertical risers must be identical in physics, ray images, and GT maps.
    convert_to_heightfield: bool = False
    kind: str = "flat"
    step_width: float = 0.5
    step_height_range: tuple[float, float] = (0.02, 0.08)
    platform_width: float = 2.0


@lru_cache(maxsize=8)
def _body_path_in_usd(usd_path, body_name, variants=()):
    """Resolve the rigid link, excluding similarly named visual descendants."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None or not stage.GetDefaultPrim():
        raise ValueError(f"Camera mounting requires a USD asset with a default prim: {usd_path}")
    for name, selection in variants:
        stage.GetDefaultPrim().GetVariantSets().GetVariantSet(name).SetVariantSelection(selection)
    default = stage.GetDefaultPrim().GetPath()
    matches = [
        prim.GetPath().MakeRelativePath(default)
        for prim in stage.Traverse()
        if prim.GetName() == body_name and prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one rigid camera parent {body_name!r} in {usd_path}, found {len(matches)}")
    return str(matches[0])


def d415_sensor_cfg(camera=None, robot_usd=A3U_PASSIVE_USD, *, resolve_mount=False, robot_variants=None):
    camera = camera or DepthCameraCfg()
    if robot_variants is None and Path(robot_usd) == A3U_PASSIVE_USD:
        robot_variants = {"Physics": "mujoco"}
    # Configuration is imported before SimulationApp starts for Kit/PhysX.
    # Do not import pxr or open a USD stage until DepthEnv is constructed.
    relative_path = (
        _body_path_in_usd(str(robot_usd), camera.parent_body, tuple(sorted((robot_variants or {}).items())))
        if resolve_mount else ".*/" + camera.parent_body
    )
    return RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + relative_path,
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=camera.optical_position, rot=camera.optical_quaternion, convention="ros"
        ),
        update_period=0.1,
        mesh_prim_paths=["/World/ground"],
        pattern_cfg=PinholeCameraPatternCfg.from_intrinsic_matrix(
            intrinsic_matrix=list(camera.isaac_intrinsic_matrix()), width=camera.width, height=camera.height
        ),
        data_types=["distance_to_image_plane"],
        max_distance=camera.max_depth,
        depth_clipping_behavior="zero",
        debug_vis=False,
    )


@configclass
class A3USuperMimicTerrainSceneCfg(A3USceneCfg):
    # Defer actual ray casting until the control-step observation accessor.
    # Otherwise a mid-decimation camera capture can be paired with a newer
    # root pose when constructing its local map anchor.
    lazy_sensor_update: bool = True
    terrain = TerrainImporterCfg(
        # Runtime importers load pxr; resolve them only after Kit has started.
        class_type="whole_body_tracking.tasks.supermimic.gmt_terrain:GmtSuperMimicTerrainImporter",
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            seed=42,
            size=(12.0, 12.0),
            border_width=2.0,
            num_rows=4,
            num_cols=4,
            curriculum=True,
            sub_terrains={
                "flat": SuperMimicTileCfg(kind="flat", proportion=0.25),
                "random_steps": SuperMimicTileCfg(kind="random_steps", proportion=0.25),
                "stairs": SuperMimicTileCfg(kind="stairs", proportion=0.25),
                "inverted_pyramid": SuperMimicTileCfg(kind="inverted_pyramid", proportion=0.25),
            },
            use_cache=False,
            color_scheme="height",
        ),
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=A3USceneCfg().terrain.physics_material,
        debug_vis=False,
    )
    depth_camera: RayCasterCameraCfg = d415_sensor_cfg()


@configclass
class TerrainObservationsCfg(ObservationsCfg):
    @configclass
    class DepthMapCfg(ObservationGroupCfg):
        value = ObservationTermCfg(func=terrain_mdp.depth_map_observation)
        concatenate_terms = True
        enable_corruption = False

    depth_map: DepthMapCfg = DepthMapCfg()

    @configclass
    class MapPoseCfg(ObservationGroupCfg):
        value = ObservationTermCfg(func=terrain_mdp.camera_map_pose)
        concatenate_terms = True
        enable_corruption = False

    map_pose: MapPoseCfg = MapPoseCfg()


def terrain_motion_cfg():
    base = CommandsCfg().motion
    options = {field.name: getattr(base, field.name) for field in fields(base) if field.name != "class_type"}
    options["motion_file"] = str(Path(__file__).resolve().parents[5] / "data/lafan1/walk1_subject1.npz")
    return TerrainMotionCommandCfg(**options)


@configclass
class TerrainCommandsCfg:
    motion: TerrainMotionCommandCfg = terrain_motion_cfg()


@configclass
class TerrainRewardsCfg:
    tracking = RewardTermCfg(func="whole_body_tracking.tasks.supermimic.depth_env:capture_reward", weight=1.0)


@configclass
class TerrainTerminationsCfg(TerminationsCfg):
    fallen = TerminationTermCfg(func="whole_body_tracking.tasks.supermimic.depth_env:fallen")
    out_of_terrain = TerminationTermCfg(func="whole_body_tracking.tasks.supermimic.depth_env:out_of_terrain", time_out=True)


@configclass
class A3USuperMimicTerrainEnvCfg(A3USuperMimicEnvCfg):
    """One policy sees measured depth maps; ground-truth maps are privileged."""

    scene: A3USuperMimicTerrainSceneCfg = A3USuperMimicTerrainSceneCfg(num_envs=256, env_spacing=12.0)
    commands: TerrainCommandsCfg = TerrainCommandsCfg()
    observations: TerrainObservationsCfg = TerrainObservationsCfg()
    rewards: TerrainRewardsCfg = TerrainRewardsCfg()
    terminations: TerrainTerminationsCfg = TerrainTerminationsCfg()
    # Isaac Lab configclass recursively mutates nested dataclasses. Keep this
    # frozen geometry dataclass serialized as a Hydra-overridable dictionary.
    depth_camera_profile: dict = asdict(DepthCameraCfg())
    terrain_map_resolution: float = 0.025
    # Cross-frame world-pose fusion would leak simulator odometry. Enable only
    # after a deployable estimator is integrated; the adapter rejects it today.
    depth_map_history_seconds: float = 0.0
    depth_noise_std: float = 0.003
    depth_dropout_probability: float = 0.01
    depth_camera_update_period: float = 0.1
    terrain_boundary_margin: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        self.configure_depth_camera()
        if not 0 <= self.terrain_boundary_margin < min(self.scene.terrain.terrain_generator.size) / 2:
            raise ValueError("Terrain boundary margin must leave a nonempty tile")

    def configure_depth_camera(self, *, resolve_mount=False):
        """Rebuild sensor geometry; resolve USD mounting only after simulator startup."""
        # Keep a user-supplied camera calibration and the actual ray pattern in
        # sync, including when a task config is built directly outside Hydra.
        control_dt = self.sim.dt * self.decimation
        frames = self.depth_camera_update_period / control_dt
        if frames < 1 or not isclose(frames, round(frames), abs_tol=1e-6):
            raise ValueError("Depth update period must be a positive integer multiple of the control timestep")
        self.scene.depth_camera = d415_sensor_cfg(
            DepthCameraCfg(**self.depth_camera_profile),
            self.scene.robot.spawn.usd_path,
            resolve_mount=resolve_mount,
            robot_variants=self.scene.robot.spawn.variants,
        )
        self.scene.depth_camera.update_period = self.depth_camera_update_period
        self.scene.lazy_sensor_update = True
