"""Export a v2 checkpoint and its exact reference/state contract for a3_deploy."""


"""
conda activate gmt_newton
cd /home/yanbo/work/code/crc/gmt

CKPT="logs/rsl_rl/a3u_flat_supermimic_gmt/2026-10-29_23-24-20/model_60000.pt"
OUT="$(dirname "$CKPT")/exported_manual_60000"

python scripts/supermimic/export_deploy.py \
  --checkpoint "$CKPT" \
  --onnx_only \
  --output "$OUT" \
&& .venv-rknn/bin/python -I tools/convert_onnx_to_rknn.py \
  "$OUT" \
  --output-dir "$OUT" \
  --overwrite
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _bootstrap

_bootstrap.setup()

import numpy as np
import torch
import yaml
from whole_body_tracking.robots.a3u import A3U_CFG
from whole_body_tracking.supermimic.exporter import export_checkpoint, load_actor
from whole_body_tracking.supermimic.protocol import GMT_TASKS
from whole_body_tracking.supermimic.mdp.reference import ReferenceBank, motion_velocity_modes
from whole_body_tracking.utils.helpers import as_xyzw_quats
from whole_body_tracking.utils.motion_data import load_motion_arrays


def _checkpoint_task(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    return payload.get("contract", {}).get("task")


def export_policy_checkpoint(checkpoint, output):
    if _checkpoint_task(checkpoint) in ("Tracking-Terrain-A3U-SuperMimic-v0", "Tracking-Terrain-A3U-SuperMimic-gmt-v0"):
        from whole_body_tracking.supermimic.depth_exporter import export_depth_checkpoint

        return export_depth_checkpoint(checkpoint, output)
    return export_checkpoint(checkpoint, output)


def export(checkpoint, motion, deploy_root, output, align_heading=False):
    if _checkpoint_task(checkpoint) in GMT_TASKS:
        raise ValueError(
            "GMT-FSQ checkpoints have a distinct controller contract. "
            "Use --onnx_only for full/split graphs; do not label them supermimic_v2."
        )
    if _checkpoint_task(checkpoint) in ("Tracking-Terrain-A3U-SuperMimic-v0", "Tracking-Terrain-A3U-SuperMimic-gmt-v0"):
        raise ValueError(
            "The existing a3_deploy supermimic_v2 motion controller has no depth-map inputs. "
            "Use --onnx_only to export the full/motion/depth/decoder graphs; "
            "a calibrated depth input contract is required before deploying this terrain policy."
        )
    sys.path.insert(0, str(deploy_root / "tools"))
    from controller_config import dump_controller

    output.mkdir(parents=True, exist_ok=False)
    payload, actor, math = load_actor(checkpoint)
    cfg = payload["config"]
    if cfg["history_length"] != 10 or cfg["future_frames"] != 10:
        raise ValueError("a3_deploy v2 currently requires history_length=future_frames=10")
    onnx_file = output / "policy.onnx"
    onnx_manifest = export_checkpoint(checkpoint, onnx_file)
    onnx_error = onnx_manifest["onnx_max_abs_error"]
    contract = payload["contract"]
    names = contract["joint_names"]
    robot_file = deploy_root / "config/a3_ultra/robot-default-param.yaml"
    robot = yaml.safe_load(robot_file.read_text())
    runtime_names = robot["joints"]
    with np.load(motion, allow_pickle=False) as source:
        arrays, order = load_motion_arrays(source, list(range(14)), names, contract["tracked_body_names"])
        arrays["body_quat_w"], _ = as_xyzw_quats(arrays["body_quat_w"], order)
        if abs(float(source["fps"]) - 50) > 1e-4:
            raise ValueError("Deployment references must be 50 Hz")
    tensors = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in arrays.items()}
    n = len(tensors["joint_pos"])
    bank = ReferenceBank(
        tensors,
        torch.tensor([0, n]),
        torch.tensor([n]),
        math.layout,
        math.kinematics,
        motion_velocity_modes([motion], contract["reference_velocity_override"]),
    )
    reference, _ = bank.frames(torch.tensor([0]), torch.tensor([0]), n)
    q, dq, root, _ = math.layout.unpack(reference[0])
    all_q = np.broadcast_to(np.array(robot["stand"]), (n, len(runtime_names))).copy()
    all_dq = np.zeros_like(all_q)
    for j, name in enumerate(names):
        all_q[:, runtime_names.index(name)] = q[:, j]
        all_dq[:, runtime_names.index(name)] = dq[:, j]
    with (output / "motion.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "time",
                "root_x",
                "root_y",
                "root_z",
                "root_qw",
                "root_qx",
                "root_qy",
                "root_qz",
                "root_vx",
                "root_vy",
                "root_vz",
                "root_wx",
                "root_wy",
                "root_wz",
            ]
            + ["q:" + j for j in runtime_names]
            + ["dq:" + j for j in runtime_names]
        )
        writer.writerows(
            np.column_stack((np.arange(n) * 0.02, root[:, :3], root[:, [6, 3, 4, 5]], root[:, 7:13], all_q, all_dq))
        )

    def gains(field):
        result = []
        for name in names:
            matches = []
            for actuator in A3U_CFG.actuators.values():
                if any(re.fullmatch(pattern, name) for pattern in actuator.joint_names_expr):
                    value = getattr(actuator, field)
                    matches.extend(
                        [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
                        if isinstance(value, dict)
                        else [value]
                    )
            if len(matches) != 1:
                raise ValueError(f"Ambiguous actuator {field} for {name}")
            result.append(matches[0])
        return result

    decimation = round(0.02 / robot["controller_dt"])
    if decimation < 1 or abs(decimation * robot["controller_dt"] - 0.02) > 1e-9:
        raise ValueError("Policy dt must be an integer multiple of controller_dt")
    policy = dict(
        schema=1,
        contract="supermimic_v2",
        graph="full",
        engine="onnx",
        models={role: str(output / info["file"]) for role, info in onnx_manifest["models"].items()},
        history=10,
        window=11,
        anchor="pelvis_link",
        align_heading=align_heading,
        initialize_action_from_state=False,
        control=dict(
            action_idx=[runtime_names.index(name) for name in names],
            decimation=decimation,
            default_joint_angle=math.default_q.tolist(),
            stiffness=gains("stiffness"),
            damping=gains("damping"),
            action_scale=contract["action_scale"],
        ),
        normalization=dict(
            clip_scales=dict(clip_observations=1e8, clip_actions=float("inf")),
            obs_scales=dict(dof_vel=1),
        ),
        enable_filter=False,
        cutoff_frequency=0,
        enable_log_record=False,
        algo_type="SuperMimic",
        size=dict(actions_size=len(names)),
    )
    runtime = {"reference": dict(type="motion", path=str(output / "motion.csv"), loop=False)}
    (output / "supermimic.yaml").write_text(dump_controller(policy, robot_file, runtime, robot_joints=runtime_names))
    (output / "manifest.json").write_text(
        json.dumps(
            dict(
                checkpoint=str(checkpoint),
                motion=str(motion),
                iteration=payload["iteration"],
                frames=n,
                onnx_max_abs_error=onnx_error,
                contract=contract,
                training_config=payload["config"],
            ),
            indent=2,
        )
        + "\n"
    )
    print(output / "supermimic.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion_file", type=Path)
    parser.add_argument(
        "--onnx_only",
        action="store_true",
        help="Export latest full/split ONNX and provenance without motion/config; terrain tasks include depth encoder",
    )
    parser.add_argument("--deploy_root", type=Path, default=Path("/home/yanbo/work/code/archon/a3_deploy"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--align_heading", action="store_true", help="Align reference yaw once at policy entry")
    args = parser.parse_args()
    if args.onnx_only:
        if args.motion_file or args.align_heading:
            parser.error("--onnx_only does not use motion or heading alignment")
        output = args.output.resolve() / "policy.onnx"
        export_policy_checkpoint(args.checkpoint.resolve(), output)
        print(output)
    else:
        if args.motion_file is None:
            parser.error("--motion_file is required for a deployment motion bundle; use --onnx_only for the policy")
        export(
            args.checkpoint.resolve(),
            args.motion_file.resolve(),
            args.deploy_root.resolve(),
            args.output.resolve(),
            args.align_heading,
        )
