"""CPU ONNX export shared by checkpoint saves and a3_deploy packaging."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .config import SuperMimicCfg
from .kinematics import A3UKinematics
from .models import MotionPolicy
from .state import StateLayout, TrackingMath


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


def load_actor(checkpoint):
    # Import lazily: runner.save calls this exporter after the checkpoint is committed.
    from .runner import validate_checkpoint

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    validate_checkpoint(payload)
    cfg = SuperMimicCfg(**payload["config"])
    state, contract = payload["algorithm"]["actor"], payload["contract"]
    # Constructing CPU modules must not advance the training process's RNG.
    with torch.random.fork_rng(devices=[]):
        fk = A3UKinematics(contract["joint_names"], contract["tracked_body_names"])
        if fk.asset_hash != contract["asset_hash"]:
            raise ValueError("Checkpoint and current A3U asset differ")
        math = TrackingMath(
            StateLayout(len(contract["joint_names"]), len(contract["tracked_body_names"])),
            state["math.default_q"],
            state["math.lower"],
            state["math.upper"],
            dt=contract["step_dt"],
            kinematics=fk,
            reward_body_velocity=contract["reward_body_velocity"],
        )
        actor = MotionPolicy(math, cfg)
        actor.load_state_dict(state)
    actor.amp = "none"
    actor.eval()
    return payload, actor, math


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def export_actor_onnx(actor, path, *, history_length=10):
    """Validate CPU FP32 inference before atomically publishing a single ONNX file."""
    import onnx
    import onnxruntime as ort

    if next(actor.parameters()).device.type != "cpu" or actor.amp != "none":
        raise ValueError("ONNX export requires a separate CPU FP32 actor")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = FlatPolicy(actor, history_length).eval()
    mean = torch.cat((actor.obs_norm.mean.repeat(history_length), actor.goal_norm.mean))[None]
    std = torch.cat((actor.obs_norm.std().repeat(history_length), actor.goal_norm.std()))[None]
    generator = torch.Generator().manual_seed(42)
    probes = [torch.zeros_like(mean), mean, mean + 0.3 * std * torch.randn(mean.shape, generator=generator)]
    with tempfile.TemporaryDirectory(prefix=path.stem + ".", dir=path.parent) as directory:
        temporary = Path(directory) / "policy.onnx"
        torch.onnx.export(
            model,
            (mean,),
            str(temporary),
            input_names=["observations"],
            output_names=["actions"],
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        onnx.checker.check_model(str(temporary))
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(temporary), sess_options=options, providers=["CPUExecutionProvider"])
        error = 0.0
        for features in probes:
            expected = model(features).numpy()
            actual = session.run(None, {"observations": features.numpy()})[0]
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError("Nonfinite output during ONNX validation")
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
            error = max(error, float(np.max(np.abs(actual - expected))))
        temporary.replace(path)
    return error


def export_checkpoint(checkpoint, output=None):
    """Export one committed checkpoint; never load the simulator or any CUDA tensors."""
    checkpoint = Path(checkpoint).resolve()
    output = Path(output) if output is not None else checkpoint.parent / "exported" / (checkpoint.stem + ".onnx")
    payload, actor, math = load_actor(checkpoint)
    cfg = payload["config"]
    error = export_actor_onnx(actor, output, history_length=cfg["history_length"])
    manifest = dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
        iteration=payload["iteration"],
        onnx_sha256=sha256(output),
        onnx_max_abs_error=error,
        validation_cases=3,
        input_name="observations",
        input_shape=[
            1,
            cfg["history_length"] * math.layout.observation_dim + cfg["future_frames"] * math.layout.goal_frame_dim,
        ],
        output_name="actions",
        output_shape=[1, math.layout.joints],
        contract=payload["contract"],
        default_q=math.default_q.tolist(),
        history_length=cfg["history_length"],
        future_frames=cfg["future_frames"],
        training_config=cfg,
    )
    sidecar = output.with_suffix(".manifest.json")
    with tempfile.TemporaryDirectory(prefix=sidecar.stem + ".", dir=output.parent) as directory:
        temporary = Path(directory) / sidecar.name
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(sidecar)
    return manifest
