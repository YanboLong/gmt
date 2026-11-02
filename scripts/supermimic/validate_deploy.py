"""Compare a3_deploy C++ observations, actions and PD targets with PyTorch across resets."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from export_deploy import load_actor
from whole_body_tracking.supermimic.mdp.geometry import heading, quat_exp, quat_inv, quat_mul, rotate
from whole_body_tracking.supermimic.mdp.reference import ReferenceBank, motion_velocity_modes
from whole_body_tracking.supermimic.runner import PolicyHistory
from whole_body_tracking.utils.helpers import as_xyzw_quats
from whole_body_tracking.utils.motion_data import load_motion_arrays


def validate(bundle, deploy_root):
    manifest = json.loads((bundle / "manifest.json").read_text())
    payload, actor, math = load_actor(manifest["checkpoint"])
    contract = payload["contract"]
    config = yaml.safe_load((bundle / "supermimic.yaml").read_text())
    robot_file = Path(config["RobotConfig"])
    robot = yaml.safe_load(robot_file.read_text())
    names = contract["joint_names"]
    with np.load(manifest["motion"], allow_pickle=False) as source:
        arrays, order = load_motion_arrays(source, list(range(14)), names, contract["tracked_body_names"])
        arrays["body_quat_w"], _ = as_xyzw_quats(arrays["body_quat_w"], order)
    tensors = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in arrays.items()}
    n = len(tensors["joint_pos"])
    bank = ReferenceBank(
        tensors,
        torch.tensor([0, n]),
        torch.tensor([n]),
        math.layout,
        math.kinematics,
        motion_velocity_modes([manifest["motion"]], contract["reference_velocity_override"]),
    )
    torch.manual_seed(23)
    history = PolicyHistory(math, 10, noisy=False)
    context = torch.zeros(1, 33)
    context[:, 0] = 1
    previous = torch.zeros(1, 29)
    align_heading = config["MotionTrackingRLConfig"].get("align_heading", False)
    alignment = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    frames, expected = [], []

    def named(values, defaults):
        out = list(defaults)
        for i, name in enumerate(names):
            out[robot["joints"].index(name)] = float(values[i])
        return out

    for t in range(32):
        refs, _ = bank.frames(torch.tensor([0]), torch.tensor([min(t * 7, n - 1)]), 11)
        q, dq, root, _ = math.layout.unpack(refs[:, 0])
        q, dq, root = q + 0.02 * torch.randn_like(q), dq + 0.1 * torch.randn_like(dq), root.clone()
        root[:, 3:7] = quat_mul(root[:, 3:7], quat_exp(0.05 * torch.randn(1, 3)))
        if align_heading:
            root[:, 3:7] = quat_mul(quat_exp(torch.tensor([[0.0, 0.0, 0.7]])), root[:, 3:7])
        root[:, 10:13] += 0.1 * torch.randn(1, 3)
        reset = t in (0, 13, 24)
        if reset:
            history.value = None
            previous.zero_()
            if align_heading:
                ref_root = math.layout.unpack(refs[:, 0])[2]
                alignment = quat_mul(heading(root[:, 3:7]), quat_inv(heading(ref_root[:, 3:7])))
        state = math.layout.pack(q, dq, root, previous)
        # Independently rotate the entire reference trajectory. The C++ goal
        # stays unchanged because its representation is globally yaw-invariant.
        aq, adq, ar, ap = math.layout.unpack(refs)
        ar = ar.clone()
        ar[..., :3] = rotate(alignment[:, None], ar[..., :3])
        ar[..., 3:7] = quat_mul(alignment[:, None], ar[..., 3:7])
        ar[..., 7:10] = rotate(alignment[:, None], ar[..., 7:10])
        ar[..., 10:13] = rotate(alignment[:, None], ar[..., 10:13])
        aligned_refs = math.layout.pack(aq, adq, ar, ap)
        history.push(state, context, aligned_refs[:, 0])
        goal = math.goal(aligned_refs[:, 0], aligned_refs[:, 1:])
        with torch.no_grad():
            action = actor(history.value, goal)
        raw = torch.cat((history.value.flatten(1), goal), -1)[0]
        target = math.default_q + torch.tensor(contract["action_scale"]) * action[0]
        expected.append(dict(observation=raw.tolist(), action=action[0].tolist(), target=named(target, robot["stand"])))
        _, _, rr, _ = math.layout.unpack(refs[0])
        samples = []
        for i in range(11):
            rq, rdq, _, _ = math.layout.unpack(refs[0, i])
            samples.append(
                dict(
                    q=named(rq, robot["stand"]),
                    dq=named(rdq, [0.0] * len(robot["joints"])),
                    pelvis=rr[i, [6, 3, 4, 5]].tolist(),
                    position=rr[i, :3].tolist(),
                    linear_velocity=rr[i, 7:10].tolist(),
                    angular_velocity=rr[i, 10:13].tolist(),
                )
            )
        frames.append(
            dict(
                time=t * 0.02,
                reset=reset,
                q=named(q[0], robot["stand"]),
                dq=named(dq[0], [0.0] * len(robot["joints"])),
                pelvis=root[0, [6, 3, 4, 5]].tolist(),
                torso=root[0, [6, 3, 4, 5]].tolist(),
                gyro=rotate(quat_inv(root[0, 3:7]), root[0, 10:13]).tolist(),
                reference=samples,
            )
        )
        previous = action.detach().clone()
    fixture = bundle / "parity_frames.yaml"
    output = bundle / "cpp_outputs.yaml"
    fixture.write_text(yaml.safe_dump(frames))
    executable = deploy_root / "build-supermimic/a3_policy_probe"
    with (bundle / "parity.log").open("w") as log:
        subprocess.run(
            [str(executable), str(robot_file), str(bundle / "supermimic.yaml"), str(fixture), str(output)],
            stdout=log,
            stderr=log,
            check=True,
            timeout=60,
        )
    actual = yaml.safe_load(output.read_text())
    errors = {}
    for key in ("observation", "action", "target"):
        a, b = np.array([row[key] for row in actual]), np.array([row[key] for row in expected])
        np.testing.assert_allclose(a, b, atol=5e-5, rtol=3e-4, err_msg=key)
        errors[key + "_max_abs_error"] = float(np.max(np.abs(a - b)))
    report = dict(frames=len(frames), resets=3, align_heading=align_heading, passed=True, **errors)
    (bundle / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--deploy_root", type=Path, default=Path("/home/yanbo/work/code/archon/a3_deploy"))
    args = parser.parse_args()
    validate(args.bundle.resolve(), args.deploy_root.resolve())
