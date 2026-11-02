"""CPU ONNX export shared by checkpoint saves and a3_deploy packaging."""

import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from .mdp.kinematics import A3UKinematics
from .task_config.mdp import resolve_mdp_cfg


class FlatPolicy(torch.nn.Module):
    """a3_deploy input: oldest-first proprioception history followed by future goals."""

    def __init__(self, actor, history_length=10):
        super().__init__()
        self.actor = actor
        self.history_length = history_length
        self.observation_dim = actor.math.layout.observation_dim
        self.history_dim = history_length * self.observation_dim

    def forward(self, features):
        history = features[:, : self.history_dim].reshape(-1, self.history_length, self.observation_dim)
        return self.actor(history, features[:, self.history_dim :])


class MotionEncoder(torch.nn.Module):
    """Reference goal -> bounded latent, including the learned goal normalization."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, cmd_flat):
        return self.actor.encode_motion(cmd_flat)


class ActionDecoder(torch.nn.Module):
    """Oldest-first raw history + encoder latent -> raw policy action."""

    def __init__(self, actor, history_length):
        super().__init__()
        self.decoder = actor.decoder
        # Normalize the flat history directly, avoiding an unnecessary reshape
        # around division in RKNN Toolkit2's graph optimizer.
        self.register_buffer("mean", actor.obs_norm.mean.repeat(history_length))
        self.register_buffer("std", actor.obs_norm.std().repeat(history_length))

    def forward(self, proprio_flat, motion_token):
        history = (proprio_flat - self.mean) / self.std
        return self.decoder(torch.cat((motion_token, history), -1))


def load_actor(checkpoint):
    # Import lazily: runner.save calls this exporter after the checkpoint is committed.
    from .runner import validate_checkpoint

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    validate_checkpoint(payload)
    from .protocol import GMT_FALL_RECOVERY_TASK, policy_types

    cfg_type, layout_type, math_type, actor_type = policy_types(payload["contract"]["task"])
    cfg = cfg_type(**payload["config"])
    cfg.validate()
    state, contract = payload["algorithm"]["actor"], payload["contract"]
    fall_recovery = contract["task"] == GMT_FALL_RECOVERY_TASK
    if contract.get("fall_recovery", False) != fall_recovery:
        raise ValueError("Checkpoint task and fall_recovery contract disagree")
    if fall_recovery:
        from dataclasses import fields

        from .task_config.mdp import RecoveryConfig

        recovery = contract.get("recovery")
        if not contract.get("passive_foot", False) or not isinstance(recovery, dict):
            raise ValueError("Fall-recovery checkpoint requires passive feet and a complete recovery contract")
        missing = {field.name for field in fields(RecoveryConfig)} - recovery.keys()
        if missing:
            raise ValueError(f"Incomplete recovery contract: missing {sorted(missing)}")
    elif "recovery" in contract:
        raise ValueError("A checkpoint without fall recovery must not contain recovery metadata")
    # Constructing CPU modules must not advance the training process's RNG.
    with torch.random.fork_rng(devices=[]):
        math = _load_math(contract, state, layout_type, math_type, fall_recovery=fall_recovery)
        actor = actor_type(math, cfg)
        actor.load_state_dict(state)
    actor.amp = "none"
    actor.eval()
    return payload, actor, math


def _load_math(contract, state, layout_type, math_type, *, fall_recovery=False):
    """Restore the same physical state/FK contract for flat and depth actors."""
    from .protocol import GMT_TASKS
    from .task_config.mdp import RecoveryConfig

    math_kwargs = {}
    if contract.get("passive_foot", False):
        from .mdp.gmt_state import GmtStateLayout
        from .mdp.passive_kinematics import PassiveA3UKinematics
        from .mdp.state import PassiveStateLayout

        sim_names, active_names = contract["sim_joint_names"], contract["joint_names"]
        if len(sim_names) != 33 or len(active_names) != 29 or sim_names[:29] != active_names:
            raise ValueError("Passive-foot checkpoint joint order must be 29 actuated joints then 4 passive joints")
        fk = PassiveA3UKinematics(sim_names, contract["tracked_body_names"])
        if contract["task"] in GMT_TASKS:
            layout = GmtStateLayout(33, len(contract["tracked_body_names"]), active_joints=29, mass_bodies=34)
        else:
            layout = PassiveStateLayout(33, len(contract["tracked_body_names"]))
        if fall_recovery:
            math_kwargs["recovery"] = RecoveryConfig(**contract["recovery"])
    else:
        # Old 29-coordinate policies remain exportable even after the
        # Flat-GMT training task changes its physical robot.
        fk = A3UKinematics(contract["joint_names"], contract["tracked_body_names"])
        layout = layout_type(len(contract["joint_names"]), len(contract["tracked_body_names"]))
    from .protocol import asset_hashes_match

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
        mdp_cfg=resolve_mdp_cfg(
            contract.get("mdp_configuration"), reward_configuration=contract.get("reward_configuration")
        ),
        **math_kwargs,
    )
    return math


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def _export_graph(model, path, probes, input_names, output_name):
    """Validate every graph against PyTorch before replacing its destination."""
    import onnx
    import onnxruntime as ort

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=path.stem + ".", dir=path.parent) as directory:
        temporary = Path(directory) / "policy.onnx"
        torch.onnx.export(
            model,
            probes[1],
            str(temporary),
            input_names=input_names,
            output_names=[output_name],
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        onnx.checker.check_model(str(temporary))
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(temporary), sess_options=options, providers=["CPUExecutionProvider"])
        error = 0.0
        for inputs in probes:
            expected = model(*inputs).numpy()
            actual = session.run(None, dict(zip(input_names, (v.numpy() for v in inputs), strict=True)))[0]
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError("Nonfinite output during ONNX validation")
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
            error = max(error, float(np.max(np.abs(actual - expected))))
        temporary.replace(path)
    return error


def _policy_probes(actor, history_length):
    if next(actor.parameters()).device.type != "cpu" or actor.amp != "none":
        raise ValueError("ONNX export requires a separate CPU FP32 actor")
    mean = torch.cat((actor.obs_norm.mean.repeat(history_length), actor.goal_norm.mean))[None]
    std = torch.cat((actor.obs_norm.std().repeat(history_length), actor.goal_norm.std()))[None]
    generator = torch.Generator().manual_seed(42)
    return [torch.zeros_like(mean), mean, mean + 0.3 * std * torch.randn(mean.shape, generator=generator)]


def export_actor_onnx(actor, path, *, history_length=10):
    return _export_graph(
        FlatPolicy(actor, history_length).eval(),
        path,
        [(v,) for v in _policy_probes(actor, history_length)],
        ["observations"],
        "actions",
    )


@torch.no_grad()
def _export_bundle(actor, directory, filenames, history_length):
    """Stage full/split graphs and verify their end-to-end equivalence."""
    full = FlatPolicy(actor, history_length).eval()
    encoder, decoder = MotionEncoder(actor).eval(), ActionDecoder(actor, history_length).eval()
    features = _policy_probes(actor, history_length)
    goals = [(v[:, full.history_dim :],) for v in features]
    decoder_inputs = [(v[:, : full.history_dim], encoder(*goal)) for v, goal in zip(features, goals, strict=True)]
    specifications = {
        "full": (full, [(v,) for v in features], ["observations"], "actions"),
        "encoder": (encoder, goals, ["cmd_flat"], "motion_token"),
        "decoder": (decoder, decoder_inputs, ["proprio_flat", "motion_token"], "actions"),
    }
    reports, sessions = _export_specifications(directory, filenames, specifications, export_graph=_export_graph)
    chain_error = 0.0
    for value in features:
        token = sessions["encoder"].run(None, {"cmd_flat": value[:, full.history_dim :].numpy()})[0]
        actions = sessions["decoder"].run(
            None,
            {
                "proprio_flat": value[:, : full.history_dim].numpy(),
                "motion_token": token,
            },
        )[0]
        expected = sessions["full"].run(None, {"observations": value.numpy()})[0]
        np.testing.assert_allclose(actions, expected, rtol=2e-4, atol=2e-5)
        chain_error = max(chain_error, float(np.max(np.abs(actions - expected))))
    return reports, chain_error


def _export_specifications(directory, filenames, specifications, *, export_graph):
    """Export and validate named graphs with the same CPU runtime/report format."""
    import onnxruntime as ort

    reports = {}
    for role, (model, probes, inputs, output) in specifications.items():
        path = directory / filenames[role]
        error = export_graph(model, path, probes, inputs, output)
        reports[role] = dict(
            file=path.name,
            sha256=sha256(path),
            max_abs_error=error,
            inputs={name: list(value.shape) for name, value in zip(inputs, probes[0], strict=True)},
            output=output,
            output_shape=list(model(*probes[0]).shape),
        )
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = {
        role: ort.InferenceSession(str(directory / name), sess_options=options, providers=["CPUExecutionProvider"])
        for role, name in filenames.items()
    }
    return reports, sessions


def _remove_legacy_exports(directory, keep, *, tasks=None):
    """Remove only numbered exports identified by our own provenance sidecar."""
    from .protocol import FLAT_TASKS

    tasks = FLAT_TASKS if tasks is None else tasks
    for path in directory.glob("model*.onnx"):
        if path.name in keep or not re.fullmatch(r"model(?:_\d+|_final)?\.onnx", path.name):
            continue
        sidecar = path.with_suffix(".manifest.json")
        try:
            metadata = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            continue
        if metadata.get("contract", {}).get("task") in tasks:
            path.unlink()
            sidecar.unlink()


def _checkpoint_manifest(checkpoint, payload, math):
    cfg = payload["config"]
    return dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
        iteration=payload["iteration"],
        validation_cases=3,
        output_name="actions",
        output_shape=[1, math.layout.action_dim],
        contract=payload["contract"],
        default_q=math.default_q[:math.layout.action_dim].tolist(),
        history_length=cfg["history_length"],
        future_frames=cfg["future_frames"],
        training_config=cfg,
    )


def _publish_bundle(output, filenames, manifest, write_bundle):
    """Validate a complete staged bundle before publishing graphs and provenance."""
    sidecar = output.with_suffix(".manifest.json")
    with tempfile.TemporaryDirectory(prefix=sidecar.stem + ".", dir=output.parent) as directory:
        staging = Path(directory)
        models, chain_error = write_bundle(staging)
        manifest.update(
            models=models,
            split_max_abs_error=chain_error,
            onnx_sha256=models["full"]["sha256"],
            onnx_max_abs_error=models["full"]["max_abs_error"],
        )
        temporary = staging / sidecar.name
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        # Validation failure leaves the entire previous set and its manifest intact.
        for filename in filenames.values():
            (staging / filename).replace(output.parent / filename)
        temporary.replace(sidecar)


def export_checkpoint(checkpoint, output=None):
    """Publish the latest full/encoder/decoder set from one committed checkpoint."""
    checkpoint = Path(checkpoint).resolve()
    output = Path(output) if output is not None else checkpoint.parent / "exported/policy.onnx"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload, actor, math = load_actor(checkpoint)
    cfg = payload["config"]
    prefix = "supermimic" if output.stem == "policy" else output.stem
    filenames = dict(full=output.name, encoder=f"{prefix}_encoder.onnx", decoder=f"{prefix}_decoder.onnx")
    manifest = _checkpoint_manifest(checkpoint, payload, math)
    manifest.update(
        input_name="observations",
        input_shape=[
            1,
            cfg["history_length"] * math.layout.observation_dim + cfg["future_frames"] * math.layout.goal_frame_dim,
        ],
    )
    _publish_bundle(
        output, filenames, manifest,
        lambda staging: _export_bundle(actor, staging, filenames, cfg["history_length"]),
    )
    _remove_legacy_exports(output.parent, set(filenames.values()))
    return manifest
