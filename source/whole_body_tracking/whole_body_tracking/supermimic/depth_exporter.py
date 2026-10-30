"""Validated latest full/split ONNX bundle for one-loop depth SuperMimic.

The graph consumes a camera-derived map, not raw depth pixels. Rectification,
metric Z conversion, calibrated projection and observed-map memory remain
explicit deterministic preprocessing shared with the training environment.
"""

import json
import re
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .depth_camera import DepthCameraCfg, LocalMapCfg
from .depth_geometry import MIN_QUERY_COVERAGE, query_depth_map
from .depth_models import DepthMapRefiner
from .exporter import MotionEncoder, _export_graph, sha256
from .kinematics import A3UKinematics

TASK = "Tracking-Terrain-A3U-SuperMimic-v0"


class DepthEncoder(nn.Module):
    """Observed [ground-z minus root-z, known] -> bounded terrain token."""

    def __init__(self, actor, perception, map_cfg):
        super().__init__()
        self.perception, self.encoder = perception, actor.terrain_encoder
        self.map_cfg = map_cfg
        self.register_buffer("map_pose", torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]))

    def forward(self, projected_map, query_pose):
        refined = self.perception(projected_map)
        # The camera updates slower than the controller. Query the capture-frame
        # map at the current relative root pose, exactly as in imagination.
        terrain = query_depth_map(
            refined, self.map_pose.expand_as(query_pose), query_pose, self.map_cfg, query_is_heading=True
        ).flatten(1)
        return torch.tanh(self.encoder(terrain))


class DepthActionDecoder(nn.Module):
    def __init__(self, actor, history_length):
        super().__init__()
        self.decoder = actor.decoder
        self.register_buffer("mean", actor.obs_norm.mean.repeat(history_length))
        self.register_buffer("std", actor.obs_norm.std().repeat(history_length))

    def forward(self, proprio_flat, motion_token, terrain_token):
        history = (proprio_flat - self.mean) / self.std
        return self.decoder(torch.cat((motion_token, history, terrain_token), -1))


class DepthPolicy(nn.Module):
    def __init__(self, actor, perception, history_length, map_cfg):
        super().__init__()
        self.motion = MotionEncoder(actor)
        self.depth = DepthEncoder(actor, perception, map_cfg)
        self.decoder = DepthActionDecoder(actor, history_length)

    def forward(self, proprio_flat, cmd_flat, projected_map, query_pose):
        return self.decoder(proprio_flat, self.motion(cmd_flat), self.depth(projected_map, query_pose))


def _validate_perception_contract(contract):
    if contract.get("task") not in (TASK, "Tracking-Terrain-A3U-SuperMimic-gmt-v0"):
        raise ValueError(f"Depth export requires task {TASK}")
    perception = contract.get("perception", {})
    if (
        perception.get("kind") != "projected_depth_height_map"
        or perception.get("height_convention") != "ground_z-minus-map_origin_z"
        or perception.get("map_channels") != ["height", "known"]
    ):
        raise ValueError("Checkpoint does not declare the expected signed-height camera-map contract")
    if perception.get("query_distance_min_coverage", MIN_QUERY_COVERAGE) != MIN_QUERY_COVERAGE:
        raise ValueError("Checkpoint query-distance confidence convention differs from this exporter")
    if perception.get("map_memory") != "latest camera frame; no simulator-pose fusion":
        raise ValueError("Checkpoint map_memory must declare the latest camera frame without historical fusion")
    camera_cfg = DepthCameraCfg(**perception["camera"])
    map_cfg = LocalMapCfg(**perception["map"])
    return camera_cfg, map_cfg


def load_depth_actor(checkpoint):
    """Load separate CPU models without changing the live trainer or its RNG."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("format_version") != 2:
        raise ValueError("Depth SuperMimic requires checkpoint format_version=2")
    from .protocol import GMT_TASKS, policy_types

    contract = payload["contract"]
    _, map_cfg = _validate_perception_contract(contract)
    cfg_type, layout_type, math_type, actor_type = policy_types(contract["task"])
    cfg = cfg_type(**payload["config"])
    cfg.validate()
    state = payload["algorithm"]["actor"]
    with torch.random.fork_rng(devices=[]):
        if contract.get("passive_foot", False):
            from .gmt_state import GmtStateLayout
            from .passive_kinematics import PassiveA3UKinematics
            from .state import PassiveStateLayout

            sim_names, active_names = contract["sim_joint_names"], contract["joint_names"]
            if len(sim_names) != 33 or len(active_names) != 29 or sim_names[:29] != active_names:
                raise ValueError("Passive-foot checkpoint joint order must be 29 active then 4 passive joints")
            fk = PassiveA3UKinematics(sim_names, contract["tracked_body_names"])
            layout = (GmtStateLayout(33, len(fk.body_names), active_joints=29, mass_bodies=34)
                      if contract["task"] in GMT_TASKS else PassiveStateLayout(33, len(fk.body_names)))
        else:
            fk = A3UKinematics(contract["joint_names"], contract["tracked_body_names"])
            layout = layout_type(len(contract["joint_names"]), len(contract["tracked_body_names"]))
        from .asset_compat import asset_hashes_match

        if not asset_hashes_match(fk.asset_hash, contract["asset_hash"]):
            raise ValueError("Checkpoint and current A3U asset differ")
        math = math_type(
            layout,
            state["math.default_q"],
            state["math.lower"],
            state["math.upper"],
            dt=contract["step_dt"],
            kinematics=fk,
            reward_body_velocity=contract["reward_body_velocity"],
        )
        actor = actor_type(math, cfg, 2 * map_cfg.ny * map_cfg.nx)
        actor.load_state_dict(state)
        perception = DepthMapRefiner(cfg.perception_width, cfg.perception_max_residual)
        perception.load_state_dict(payload["algorithm"]["perception"])
    actor.amp = "none"
    return payload, actor.eval(), perception.eval(), math


def _depth_probes(actor, history_length, map_cfg):
    generator = torch.Generator().manual_seed(42)
    history = actor.obs_norm.mean.repeat(history_length)[None]
    history_std = actor.obs_norm.std().repeat(history_length)[None]
    goal, goal_std = actor.goal_norm.mean[None], actor.goal_norm.std()[None]
    empty_map = history.new_zeros(1, 2, map_cfg.ny, map_cfg.nx)
    flat_map = empty_map.clone()
    flat_map[:, 0], flat_map[:, 1] = -0.9, 1.0
    partial_map = flat_map.clone()
    partial_map[:, 0] += torch.randn(1, map_cfg.ny, map_cfg.nx, generator=generator) * 0.1
    partial_map[:, 1] = (torch.rand(1, map_cfg.ny, map_cfg.nx, generator=generator) > 0.3).float()
    partial_map[:, 0] *= partial_map[:, 1]
    identity = history.new_tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    moved = history.new_tensor([[0.08, -0.04, 0.03, 0.0, 0.0, 0.04997917, 0.99875026]])
    return [
        (torch.zeros_like(history), torch.zeros_like(goal), empty_map, identity),
        (history, goal, flat_map, identity),
        (
            history + 0.3 * history_std * torch.randn(history.shape, generator=generator),
            goal + 0.3 * goal_std * torch.randn(goal.shape, generator=generator),
            partial_map,
            moved,
        ),
    ]


@torch.no_grad()
def _export_depth_bundle(actor, perception, directory, filenames, history_length, map_cfg):
    import onnxruntime as ort

    policy = DepthPolicy(actor, perception, history_length, map_cfg).eval()
    probes = _depth_probes(actor, history_length, map_cfg)
    specifications = {
        "full": (policy, probes, ["proprio_flat", "cmd_flat", "projected_map", "query_pose"], "actions"),
        "encoder": (policy.motion, [(v[1],) for v in probes], ["cmd_flat"], "motion_token"),
        "depth_encoder": (
            policy.depth,
            [(v[2], v[3]) for v in probes],
            ["projected_map", "query_pose"],
            "terrain_token",
        ),
        "decoder": (
            policy.decoder,
            [(p, policy.motion(c), policy.depth(d, q)) for p, c, d, q in probes],
            ["proprio_flat", "motion_token", "terrain_token"],
            "actions",
        ),
    }
    reports = {}
    for role, (model, inputs, names, output) in specifications.items():
        path = directory / filenames[role]
        error = _export_graph(model, path, inputs, names, output)
        reports[role] = dict(
            file=path.name,
            sha256=sha256(path),
            max_abs_error=error,
            inputs={name: list(value.shape) for name, value in zip(names, inputs[0], strict=True)},
            output=output,
            output_shape=list(model(*inputs[0]).shape),
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = {
        role: ort.InferenceSession(str(directory / name), sess_options=options, providers=["CPUExecutionProvider"])
        for role, name in filenames.items()
    }
    chain_error = 0.0
    for proprio, command, projected_map, query_pose in probes:
        motion = sessions["encoder"].run(None, {"cmd_flat": command.numpy()})[0]
        terrain = sessions["depth_encoder"].run(
            None, {"projected_map": projected_map.numpy(), "query_pose": query_pose.numpy()}
        )[0]
        split = sessions["decoder"].run(
            None, {"proprio_flat": proprio.numpy(), "motion_token": motion, "terrain_token": terrain}
        )[0]
        full = sessions["full"].run(
            None,
            {
                "proprio_flat": proprio.numpy(),
                "cmd_flat": command.numpy(),
                "projected_map": projected_map.numpy(),
                "query_pose": query_pose.numpy(),
            },
        )[0]
        np.testing.assert_allclose(split, full, rtol=2e-4, atol=2e-5)
        chain_error = max(chain_error, float(np.max(np.abs(split - full))))
        refined = perception(projected_map)
        terrain_features = query_depth_map(refined, policy.depth.map_pose, query_pose, map_cfg).flatten(1)
        expected = actor(
            proprio.reshape(-1, history_length, actor.math.layout.observation_dim), command, terrain_features
        ).numpy()
        np.testing.assert_allclose(full, expected, rtol=2e-4, atol=2e-5)
    return reports, chain_error


def _remove_legacy_depth_exports(directory, keep):
    for path in directory.glob("model*.onnx"):
        if path.name in keep or not re.fullmatch(r"model(?:_\d+|_final)?\.onnx", path.name):
            continue
        sidecar = path.with_suffix(".manifest.json")
        try:
            metadata = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            continue
        if metadata.get("contract", {}).get("task") in (TASK, "Tracking-Terrain-A3U-SuperMimic-gmt-v0"):
            path.unlink()
            sidecar.unlink()


def export_depth_checkpoint(checkpoint, output=None):
    """Publish one latest full/motion/depth/decoder bundle after CPU ORT checks."""
    checkpoint = Path(checkpoint).resolve()
    output = Path(output) if output is not None else checkpoint.parent / "exported/policy.onnx"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload, actor, perception, math = load_depth_actor(checkpoint)
    _, map_cfg = _validate_perception_contract(payload["contract"])
    cfg = payload["config"]
    prefix = "supermimic" if output.stem == "policy" else output.stem
    filenames = dict(
        full=output.name,
        encoder=f"{prefix}_encoder.onnx",
        depth_encoder=f"{prefix}_depth_encoder.onnx",
        decoder=f"{prefix}_decoder.onnx",
    )
    manifest = dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
        iteration=payload["iteration"],
        validation_cases=3,
        input_names=["proprio_flat", "cmd_flat", "projected_map", "query_pose"],
        input_shapes=[
            [1, cfg["history_length"] * math.layout.observation_dim],
            [1, cfg["future_frames"] * math.layout.goal_frame_dim],
            [1, 2, map_cfg.ny, map_cfg.nx],
            [1, 7],
        ],
        output_name="actions",
        output_shape=[1, math.layout.action_dim],
        contract=payload["contract"],
        default_q=math.default_q[:math.layout.action_dim].tolist(),
        history_length=cfg["history_length"],
        future_frames=cfg["future_frames"],
        training_config=cfg,
        preprocessing=dict(
            included_in_onnx=False,
            input="rectified optical-axis Z depth in metres, plus calibrated camera/root poses",
            output="capture-heading projected_map: ground height minus capture root z, observed mask",
            query_pose="current root relative to map capture heading: xyz metres + heading quaternion xyzw",
            query_distance_min_coverage=MIN_QUERY_COVERAGE,
            query_distance_low_confidence="distance attenuated by coverage/min_coverage below min_coverage",
            implementation="whole_body_tracking.supermimic.depth_camera.project_depth_to_map",
            memory=(
                "latest camera frame only, held in capture heading between updates; reset on episode/controller entry"
            ),
        ),
    )
    sidecar = output.with_suffix(".manifest.json")
    with tempfile.TemporaryDirectory(prefix=sidecar.stem + ".", dir=output.parent) as directory:
        staging = Path(directory)
        models, chain_error = _export_depth_bundle(
            actor, perception, staging, filenames, cfg["history_length"], map_cfg
        )
        manifest.update(
            models=models,
            split_max_abs_error=chain_error,
            onnx_sha256=models["full"]["sha256"],
            onnx_max_abs_error=models["full"]["max_abs_error"],
        )
        temporary = staging / sidecar.name
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        for filename in filenames.values():
            (staging / filename).replace(output.parent / filename)
        temporary.replace(sidecar)
    _remove_legacy_depth_exports(output.parent, set(filenames.values()))
    return manifest
