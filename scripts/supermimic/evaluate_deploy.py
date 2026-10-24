"""Run exported SuperMimic through a3_deploy's actual FSM, ONNX controller and MuJoCo backend."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def evaluate(bundle, deploy_root, output, initialization):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((bundle / "manifest.json").read_text())
    config = yaml.safe_load((bundle / "supermimic.yaml").read_text())
    policy = config["MotionTrackingRLConfig"]
    policy_file = policy["PolicyFile"] if "PolicyFile" in policy else policy["models"]["full"]
    original_robot = Path(config["RobotConfig"])
    robot = yaml.safe_load(original_robot.read_text())
    robot_name = robot["name"]
    expected_robot = deploy_root / "config" / robot_name / "robot-default-param.yaml"
    if original_robot.resolve() != expected_robot.resolve():
        raise ValueError("The exported bundle must use this deployment's common robot configuration")

    # Keep the complete registry; automatic entry uses the SuperMimic FSM binding.
    # Isolate this run's SuperMimic weights and simulation settings from the
    # normal deployment, without bypassing any other controller's preflight.
    deployment = output / "deployment"
    shutil.copytree(deploy_root / "config", deployment / "config")
    for folder in ("assets", "policy"):
        (deployment / folder).symlink_to(deploy_root / folder, target_is_directory=True)
    (deployment / "config/robot.yaml").write_text(yaml.safe_dump({"robot": robot_name}))
    # Offline evaluation is entirely config driven, including inactive controllers.
    for path in (deployment / "config" / robot_name).glob("*.yaml"):
        document = yaml.safe_load(path.read_text())
        reference_config = (document.get("RuntimeConfig") or {}).get("reference")
        if reference_config:
            reference_config["type"] = "motion"
            path.write_text(yaml.safe_dump(document, sort_keys=False))
    robot_path = deployment / "config" / robot_name / "robot-default-param.yaml"
    controller_path = robot_path.parent / "a3_supermimic.yaml"

    # Rebase absolute state bindings as well as EngineAI's ../config/... form.
    for key, value in list(robot.items()):
        if not key.endswith("_config_file"):
            continue
        source = (
            deploy_root / value[3:] if value.startswith("../config/") else original_robot.parent / value
        ).resolve()
        try:
            relative = source.relative_to((deploy_root / "config").resolve())
        except ValueError as error:
            raise ValueError(f"Evaluation requires {key} to reside in the deployment config tree: {source}") from error
        robot[key] = str(deployment / "config" / relative)
    robot["supermimic_config_file"] = str(controller_path)

    def absolute(value):
        return str((original_robot.parent / value).resolve())

    # Isolate logging and simulation-only settings from the user's deployment files.
    simulation = yaml.safe_load(Path(absolute(robot["simulation"])).read_text())
    simulation["mjcf"] = absolute(simulation["mjcf"])
    simulation["noise"]["enabled"] = False
    simulation["fixed_base"] = False
    (output / "simulation.yaml").write_text(yaml.safe_dump(simulation, sort_keys=False))
    robot["urdf"] = absolute(robot["urdf"])
    robot["simulation"] = str(output / "simulation.yaml")
    for key in ("input", "aimrt"):
        robot["deployment"][key] = absolute(robot["deployment"][key])
    robot["deployment"]["backend"] = "mujoco"
    robot["policy_output"]["enabled"] = False
    robot["external"]["enabled"] = False
    robot["logging"].update(observations=False, tokens=False, console_period=0, rotate_bytes=512 * 1024**2)
    robot_path.write_text(yaml.safe_dump(robot, sort_keys=False))
    config["RobotConfig"] = str(robot_path)
    controller_path.write_text(yaml.safe_dump(config, sort_keys=False))
    reference = read_csv(bundle / "motion.csv")
    ref_times = np.array([float(row["time"]) for row in reference])
    duration = float(ref_times[-1])
    dt = float(robot["controller_dt"])
    trace = output / "trace.csv"
    command = [
        str(deploy_root / "build-supermimic/sim"),
        "--root",
        str(deployment),
        "--headless",
        "--backend",
        "mujoco",
        "--auto",
        "supermimic",
        "--steps",
        str(math.ceil(duration / dt) + 3),
        "--trace",
        str(trace),
    ]
    if initialization == "reference":
        command.append("--reference-initialization")
    (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    started = time.perf_counter()
    with (output / "simulation.log").open("w") as log:
        subprocess.run(command, cwd=output, stdout=log, stderr=log, check=True, timeout=max(120, duration * 10))
    elapsed = time.perf_counter() - started
    loaded = [
        line.split()[2]
        for line in (output / "simulation.log").read_text().splitlines()
        if line.startswith("[controllers] loaded ")
    ]
    if list(output.glob("trace.csv.[0-9]*")):
        raise RuntimeError("Trace rotated; increase rotation limit before evaluating the whole clip")
    rows = read_csv(trace)
    first = next(i for i, row in enumerate(rows) if row["mode"].upper() == "TRACK")
    start_time = float(rows[first]["time"])
    rows = [row for row in rows[first:] if float(row["time"]) - start_time <= duration + 1e-7]
    times = np.array([float(row["time"]) - start_time for row in rows])
    if times[-1] < duration - dt / 2:
        raise RuntimeError("Simulation ended before the complete motion was evaluated")

    def values(source, keys):
        return np.array([[float(row[k]) for k in keys] for row in source])

    def interpolate(keys):
        ref = values(reference, keys)
        return np.stack([np.interp(times, ref_times, ref[:, i]) for i in range(ref.shape[1])], -1)

    joints = manifest["contract"]["joint_names"]
    q_error = values(rows, ["q:" + name for name in joints]) - interpolate(["q:" + name for name in joints])
    position = values(rows, ["base_x", "base_y", "base_z"])
    ref_position = interpolate(["root_x", "root_y", "root_z"])
    ref_ori = Slerp(ref_times, Rotation.from_quat(values(reference, ["root_qx", "root_qy", "root_qz", "root_qw"])))
    ref_rot = ref_ori(np.clip(times, ref_times[0], ref_times[-1]))
    rot = Rotation.from_quat(values(rows, ["pelvis:qx", "pelvis:qy", "pelvis:qz", "pelvis:qw"]))
    align_heading = config["MotionTrackingRLConfig"].get("align_heading", False)
    if align_heading:
        robot_r, ref_r = rot.as_matrix()[0], ref_rot.as_matrix()[0]
        yaw = np.arctan2(robot_r[1, 0], robot_r[0, 0]) - np.arctan2(ref_r[1, 0], ref_r[0, 0])
        alignment = Rotation.from_rotvec([0, 0, yaw])
        anchor = np.array([position[0, 0], position[0, 1], ref_position[0, 2]])
        ref_position = alignment.apply(ref_position - ref_position[0]) + anchor
        ref_rot = alignment * ref_rot
    p_error = position - ref_position
    tilt_error = np.abs(rot.as_matrix()[:, 2, 2] - ref_rot.as_matrix()[:, 2, 2])
    orientation_error = (ref_rot.inv() * rot).magnitude()
    failed = (np.abs(p_error[:, 2]) > 0.25) | (tilt_error > 0.8)
    bad_mode = np.array([row["mode"].upper() != "TRACK" for row in rows])
    failure = np.flatnonzero(failed | bad_mode)
    end = int(failure[0]) + 1 if len(failure) else len(rows)
    inference = values(rows, ["inference_ms"])[:, 0]
    inference = inference[inference > 0]
    report = dict(
        checkpoint=manifest["checkpoint"],
        iteration=manifest["iteration"],
        motion=manifest["motion"],
        artifact_sha256={
            "physics_model": hashlib.sha256(Path(simulation["mjcf"]).read_bytes()).hexdigest(),
            "policy": hashlib.sha256((bundle / policy_file).read_bytes()).hexdigest(),
            "simulation_binary": hashlib.sha256(Path(command[0]).read_bytes()).hexdigest(),
        },
        physics_model=simulation["mjcf"],
        loaded_controllers=loaded,
        deployment_root=str(deployment),
        initialization=initialization,
        align_heading=align_heading,
        position_metric="reference translated/rotated to entry XY/yaw"
        if align_heading
        else "original reference world frame",
        protocol="a3_deploy FSM + C++ ONNX + MuJoCo, noise off, full clip; training height/tilt failure thresholds",
        controller_dt_s=dt,
        policy_dt_s=0.02,
        reference_duration_s=duration,
        simulated_duration_s=float(times[-1]),
        wall_s=elapsed,
        completed=not len(failure),
        first_failure_s=float(times[failure[0]]) if len(failure) else None,
        first_failure_frame=int(math.floor((times[failure[0]] + 1e-7) / 0.02)) if len(failure) else None,
        samples_before_failure=end,
        joint_rmse_rad_before_failure=float(np.sqrt(np.mean(q_error[:end] ** 2))),
        root_position_rmse_m_before_failure=float(np.sqrt(np.mean(np.sum(p_error[:end] ** 2, -1)))),
        root_orientation_rmse_rad_before_failure=float(np.sqrt(np.mean(orientation_error[:end] ** 2))),
        joint_rmse_rad_full_trace=float(np.sqrt(np.mean(q_error**2))),
        initial_joint_max_error_rad=float(np.max(np.abs(q_error[0]))),
        initial_root_position_error_m=float(np.linalg.norm(p_error[0])),
        initial_orientation_error_rad=float(orientation_error[0]),
        inference_mean_ms=float(inference.mean()),
        inference_p95_ms=float(np.percentile(inference, 95)),
        fault_rows=int(bad_mode.sum()),
        note="This is a deployment simulation evaluation, not a hardware test or normalized training reward.",
    )
    initial_error = max(
        report[k]
        for k in ("initial_joint_max_error_rad", "initial_root_position_error_m", "initial_orientation_error_rad")
    )
    if initialization == "reference" and initial_error > 1e-5:
        raise RuntimeError("Reference initialization was not preserved at the first policy tick")
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deploy_root", type=Path, default=Path("/home/yanbo/work/code/archon/a3_deploy"))
    parser.add_argument("--initialization", choices=("reference", "default"), default="reference")
    args = parser.parse_args()
    evaluate(args.bundle.resolve(), args.deploy_root.resolve(), args.output.resolve(), args.initialization)
