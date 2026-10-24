"""Audit the installed A3U controller against its checkpoint, on CPU without training."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from export_deploy import load_actor
from whole_body_tracking.robots.a3u import A3U_ACTION_SCALE, A3U_CFG, JOINT_ORDER
from whole_body_tracking.supermimic.geometry import rotate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def actuator_value(name, field):
    matches = []
    for actuator in A3U_CFG.actuators.values():
        if any(re.fullmatch(pattern, name) for pattern in actuator.joint_names_expr):
            value = getattr(actuator, field)
            matches.extend(
                [float(v) for pattern, v in value.items() if re.fullmatch(pattern, name)]
                if isinstance(value, dict)
                else [float(value)]
            )
    if len(matches) != 1:
        raise ValueError(f"Ambiguous {field} for {name}: {matches}")
    return matches[0]


def audit(deploy, output, trace):
    sys.path.insert(0, str(deploy / "tools"))
    from controller_config import load_policy

    output.mkdir(parents=True, exist_ok=False)
    config_path = deploy / "config/a3_ultra/a3_supermimic.yaml"
    document = yaml.safe_load(config_path.read_text())
    config = load_policy(config_path)
    robot_path = (config_path.parent / document["RobotConfig"]).resolve()
    robot = yaml.safe_load(robot_path.read_text())
    onnx = (config_path.parent / config["models"]["full"]).resolve()
    manifest = json.loads(onnx.with_suffix(".manifest.json").read_text())
    checkpoint = Path(manifest["checkpoint"])
    payload, actor, math = load_actor(checkpoint)
    contract = payload["contract"]
    names = contract["joint_names"]
    runtime_names = robot["joints"]
    index = [runtime_names.index(name) for name in names]
    assert names == config["joints"] == JOINT_ORDER
    assert manifest["contract"] == contract
    np.testing.assert_array_equal(config["default"], math.default_q.numpy())
    np.testing.assert_array_equal(config["scale"], contract["action_scale"])
    train_kp = [actuator_value(name, "stiffness") for name in names]
    train_kd = [actuator_value(name, "damping") for name in names]
    np.testing.assert_array_equal(config["kp"], train_kp)
    np.testing.assert_array_equal(config["kd"], train_kd)
    np.testing.assert_allclose(config["scale"], [A3U_ACTION_SCALE[n] for n in names], atol=3e-8, rtol=0)
    assert config["dt"] == contract["step_dt"] == 0.02
    assert config["filter_hz"] == 0 and not config["initialize_action_from_state"]

    repo = Path(__file__).resolve().parents[2]
    frozen = json.loads((repo / "logs/supermimic/experiment_bones_v2_shared/inputs.json").read_text())
    source_hashes = {p: sha(repo / p) == digest for p, digest in frozen["source"].items()}
    assert all(source_hashes.values()), source_hashes
    # The original exported ONNX is the provenance anchor for the installed file.
    exported = repo / "logs/supermimic/manual_guide_34000/bundle/policy.onnx"
    if payload["iteration"] == 34000:
        assert sha(onnx) == sha(exported)

    def named(values, baseline):
        result = np.array(baseline, dtype=float)
        result[index] = np.asarray(values)
        return result.tolist()

    standing = dict(
        q=list(robot["stand"]),
        dq=[0.0] * len(runtime_names),
        pelvis=[1.0, 0.0, 0.0, 0.0],
        torso=[1.0, 0.0, 0.0, 0.0],
        gyro=[0.0] * 3,
    )
    cases = [("deployment_stand", standing)]
    nominal = dict(standing, q=named(math.default_q, robot["stand"]))
    cases.append(("training_nominal", nominal))
    first = None
    if trace:
        with trace.open() as stream:
            first = next(row for row in csv.DictReader(stream) if row["mode"] == "TRACK")
        measured = dict(
            q=[float(first["q:" + n]) for n in runtime_names],
            dq=[float(first["dq:" + n]) for n in runtime_names],
            pelvis=[float(first["pelvis:" + k]) for k in ("qw", "qx", "qy", "qz")],
            torso=[float(first["torso:" + k]) for k in ("qw", "qx", "qy", "qz")],
            gyro=[float(first["pelvis:" + k]) for k in ("gx", "gy", "gz")],
        )
        cases.append(("recorded_entry", measured))
    for j, name in enumerate(names):
        values = np.array(nominal["q"])
        values[index[j]] += 0.04
        velocity = np.zeros(len(runtime_names))
        velocity[index[j]] = 0.07
        cases.append(("joint_probe:" + name, dict(nominal, q=values.tolist(), dq=velocity.tolist())))
    fixtures, expected = [], []
    for _label, state in cases:
        q = torch.tensor(np.array(state["q"])[index], dtype=torch.float32)[None]
        dq = torch.tensor(np.array(state["dq"])[index], dtype=torch.float32)[None]
        quat = torch.tensor(state["pelvis"], dtype=torch.float32)[[1, 2, 3, 0]][None]
        quat = quat / quat.norm(dim=-1, keepdim=True)
        root = torch.zeros(1, 13)
        root[:, 3:7] = quat
        root[:, 10:13] = rotate(quat, torch.tensor(state["gyro"], dtype=torch.float32)[None])
        previous = torch.zeros(1, 29)
        current = math.layout.pack(q, dq, root, previous)
        refroot = root.clone()
        refroot[:, 7:13] = 0
        ref = math.layout.pack(q, torch.zeros_like(dq), refroot, previous)
        context = torch.zeros(1, 33)
        context[:, 0] = 1
        obs = math.observation(current, context, ref)
        history = obs[:, None].expand(-1, 10, -1)
        goal = math.goal(ref, ref[:, None].expand(-1, 10, -1))
        with torch.no_grad():
            action = actor(history, goal)[0]
        target = math.default_q + torch.tensor(contract["action_scale"]) * action
        expected.append(
            dict(
                observation=torch.cat((history.flatten(1), goal), -1)[0].tolist(),
                action=action.tolist(),
                target=named(target, robot["stand"]),
                kp=named(train_kp, robot["kp"]),
                kd=named(train_kd, robot["kd"]),
            )
        )
        ref_frame = dict(
            q=state["q"],
            dq=[0.0] * len(runtime_names),
            pelvis=state["pelvis"],
            position=[0.0] * 3,
            linear_velocity=[0.0] * 3,
            angular_velocity=[0.0] * 3,
        )
        fixtures.append(dict(state, reset=True, time=0.0, reference=[ref_frame] * 11))
    fixture_path, result_path = output / "frames.yaml", output / "cpp_outputs.yaml"
    fixture_path.write_text(yaml.safe_dump(fixtures, sort_keys=False))
    probe = deploy / "build-supermimic/a3_policy_probe"
    with (output / "probe.log").open("w") as stream:
        subprocess.run(
            [str(probe), str(robot_path), str(config_path), str(fixture_path), str(result_path)],
            check=True,
            stdout=stream,
            stderr=stream,
            timeout=60,
        )
    actual = yaml.safe_load(result_path.read_text())
    errors = {}
    for field in ("observation", "action", "target", "kp", "kd"):
        a, b = np.array([row[field] for row in actual]), np.array([row[field] for row in expected])
        np.testing.assert_allclose(a, b, atol=5e-5, rtol=3e-4, err_msg=field)
        errors[field] = float(np.max(np.abs(a - b)))
    standing_results = {}
    for i, (label, state) in enumerate(cases[: 3 if trace else 2]):
        delta = np.array(actual[i]["target"])[index] - np.array(state["q"])[index]
        order = np.argsort(np.abs(delta))[::-1]
        standing_results[label] = dict(
            max_target_change_rad=float(np.max(np.abs(delta))),
            largest_targets=[
                dict(
                    joint=names[j],
                    q=float(state["q"][index[j]]),
                    target=float(actual[i]["target"][index[j]]),
                    delta_rad=float(delta[j]),
                    action=float(actual[i]["action"][j]),
                )
                for j in order[:6]
            ],
        )
        if label == "recorded_entry":
            observed = np.array([float(first["target:" + n]) for n in runtime_names])
            standing_results[label]["cpp_target_vs_trace_max_error"] = float(
                np.max(np.abs(observed - actual[i]["target"]))
            )

    # Inspect the compiled MuJoCo model by joint name, including transmission.
    import mujoco

    simulation = yaml.safe_load((robot_path.parent / robot["simulation"]).read_text())
    model_path = (robot_path.parent / simulation["mjcf"]).resolve()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    rows = []
    for j, name in enumerate(names):
        joint = model.joint(name)
        acts = np.flatnonzero(model.actuator_trnid[:, 0] == joint.id)
        assert len(acts) == 1
        aid = int(acts[0])
        np.testing.assert_array_equal(model.actuator_gear[aid], [1, 0, 0, 0, 0, 0])
        assert model.actuator_gainprm[aid, 0] == 1 and model.actuator_biastype[aid] == 0
        dof = int(joint.dofadr[0])
        rows.append(
            dict(
                joint=name,
                policy_index=j,
                runtime_index=index[j],
                mujoco_joint_id=int(joint.id),
                mujoco_qpos_address=int(joint.qposadr[0]),
                mujoco_actuator_id=aid,
                training_kp=train_kp[j],
                yaml_kp=config["kp"][j],
                command_kp=actual[0]["kp"][index[j]],
                training_kd=train_kd[j],
                yaml_kd=config["kd"][j],
                command_kd=actual[0]["kd"][index[j]],
                checkpoint_scale=contract["action_scale"][j],
                yaml_scale=config["scale"][j],
                checkpoint_default=float(math.default_q[j]),
                yaml_default=config["default"][j],
                deployment_stand=robot["stand"][index[j]],
                training_armature=actuator_value(name, "armature"),
                mujoco_armature=float(model.dof_armature[dof]),
                mujoco_passive_damping=float(model.dof_damping[dof]),
                mujoco_frictionloss=float(model.dof_frictionloss[dof]),
                training_effort_limit=actuator_value(name, "joint_effort_limit"),
                deployment_effort_limit=robot["effort"][index[j]],
                model_effort_limit=model.jnt_actfrcrange[joint.id].tolist(),
            )
        )
    with (output / "joints.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        checkpoint=str(checkpoint),
        iteration=payload["iteration"],
        policy=str(onnx),
        policy_sha256=sha(onnx),
        probe_sha256=sha(probe),
        installed_config=str(config_path),
        joint_count=len(names),
        runtime_joint_count=len(runtime_names),
        joint_order_matches=True,
        mapping_by_name=True,
        kp_kd_scale_default_match=True,
        frozen_training_source_hashes=source_hashes,
        probe_cases=len(cases),
        cpu_cpp_max_abs_errors=errors,
        stationary_reference_outputs=standing_results,
        joints=rows,
        timing=dict(
            training_outer_dt_s=0.005,
            training_newton_substeps=2,
            training_policy_dt_s=contract["step_dt"],
            deployment_physics_dt_s=simulation["physics_dt"],
            deployment_controller_dt_s=robot["controller_dt"],
            deployment_policy_dt_s=config["dt"],
        ),
        physics_differences=dict(
            armature_mismatched_joints=[
                row["joint"] for row in rows if abs(row["training_armature"] - row["mujoco_armature"]) > 1e-8
            ],
            effort_limit_mismatches=[
                {key: row[key] for key in ("joint", "training_effort_limit", "deployment_effort_limit")}
                for row in rows
                if row["training_effort_limit"] != row["deployment_effort_limit"]
            ],
            deployment_additional_passive_damping={row["joint"]: row["mujoco_passive_damping"] for row in rows},
        ),
        notes=[
            "CPU inference and compiled MuJoCo inspection only; no training or robot connection.",
            "Checkpoint stores joint order/default/scale; Kp/Kd are checked against "
            "hash-verified frozen training source and actual C++ commands.",
            "Matching controller parameters does not imply identical physics models or successful standing.",
        ],
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k not in ("joints", "frozen_training_source_hashes")}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy_root", type=Path, default=Path("/home/yanbo/work/code/archon/a3_deploy"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    audit(args.deploy_root.resolve(), args.output.resolve(), args.trace.resolve() if args.trace else None)
