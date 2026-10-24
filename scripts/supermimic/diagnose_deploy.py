"""Isolate deployment model differences on copies while preserving the fixed benchmark.

These are diagnostic simulations of one saved policy and reference, not changes to
the training environment, deployment defaults, or the full-library evaluation.
"""

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from evaluate_deploy import evaluate
from export_deploy import A3U_CFG


def armature_values(names):
    result = {}
    for name in names:
        values = []
        for actuator in A3U_CFG.actuators.values():
            if any(re.fullmatch(pattern, name) for pattern in actuator.joint_names_expr):
                value = actuator.armature
                values += (
                    [float(v) for pattern, v in value.items() if re.fullmatch(pattern, name)]
                    if isinstance(value, dict)
                    else [float(value)]
                )
        if len(values) != 1:
            raise ValueError(f"Ambiguous armature for {name}")
        result[name] = values[0]
    return result


def diagnose(bundle, original_run, deploy_root, output):
    output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load((bundle / "supermimic.yaml").read_text())
    policy = config["MotionTrackingRLConfig"]
    policy_file = policy["PolicyFile"] if "PolicyFile" in policy else policy["models"]["full"]
    manifest = json.loads((bundle / "manifest.json").read_text())
    # Use the already-evaluated configuration so initialization, gains, reference,
    # timing and all non-varied physics settings match the fixed deployment test.
    robot = yaml.safe_load((original_run / "robot.yaml").read_text())
    simulation = yaml.safe_load((original_run / "simulation.yaml").read_text())
    source_model = Path(simulation["mjcf"])
    source_xml = source_model.read_bytes()
    joints = set(manifest["contract"]["joint_names"])
    armatures = armature_values(joints)
    original = json.loads((original_run / "evaluation.json").read_text())
    if original["checkpoint"] != manifest["checkpoint"] or original["motion"] != manifest["motion"]:
        raise ValueError("Baseline run and policy bundle differ")
    if original["initialization"] != "reference" or original["align_heading"]:
        raise ValueError("Diagnostics require the fixed reference-initialized, unaligned protocol")
    report = dict(
        checkpoint=manifest["checkpoint"],
        motion=manifest["motion"],
        baseline=str(original_run),
        source_model=str(source_model),
        source_model_sha256=hashlib.sha256(source_xml).hexdigest(),
        policy_sha256=hashlib.sha256((bundle / policy_file).read_bytes()).hexdigest(),
        note="Controlled model variants for this clip only; the original model and fixed benchmark remain unchanged.",
        variants=[],
    )
    for variant in ("baseline", "armature", "friction_1", "armature_friction_1", "zero_passive_damping"):
        directory = output / variant
        directory.mkdir()
        tree = ET.fromstring(source_xml)
        if tree.findall("include"):
            raise ValueError("Included MJCF models need explicit path handling")
        compiler = tree.find("compiler")
        compiler.set("meshdir", str((source_model.parent / compiler.get("meshdir", ".")).resolve()))
        found, edits = set(), []
        for joint in tree.findall(".//worldbody//joint"):
            name = joint.get("name")
            if name not in joints:
                continue
            found.add(name)
            if variant in {"armature", "armature_friction_1"}:
                edits.append(
                    dict(joint=name, property="armature", before=joint.get("armature", "0"), after=armatures[name])
                )
                joint.set("armature", str(armatures[name]))
            if variant == "zero_passive_damping":
                edits.append(dict(joint=name, property="damping", before=joint.get("damping", "0"), after=0))
                joint.set("damping", "0")
        if found != joints:
            raise ValueError(f"Model joints differ from policy: {sorted(joints - found)}")
        if variant in {"friction_1", "armature_friction_1"}:
            for geom in tree.iter("geom"):
                if geom.get("friction"):
                    before = geom.get("friction")
                    values = before.split()
                    values[0] = "1"
                    geom.set("friction", " ".join(values))
                    edits.append(
                        dict(geom=geom.get("name", "default"), property="friction", before=before, after=values)
                    )
        model_file = directory / "model.xml"
        ET.ElementTree(tree).write(model_file, encoding="unicode")
        simulation_file = directory / "simulation.yaml"
        simulation_file.write_text(yaml.safe_dump(dict(simulation, mjcf=str(model_file))))
        robot_file = directory / "robot.yaml"
        robot_file.write_text(yaml.safe_dump(dict(robot, simulation=str(simulation_file))))
        variant_bundle = directory / "bundle"
        variant_bundle.mkdir()
        (variant_bundle / "supermimic.yaml").write_text(yaml.safe_dump(dict(config, RobotConfig=str(robot_file))))
        (variant_bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (variant_bundle / "motion.csv").symlink_to(bundle / "motion.csv")
        evaluate(variant_bundle, deploy_root, directory / "run", "reference")
        result = json.loads((directory / "run/evaluation.json").read_text())
        if variant == "baseline":
            # First establish that path relocation/XML serialization did not
            # alter the reference experiment before attributing any differences.
            for key in ("completed", "first_failure_frame", "fault_rows"):
                if result[key] != original[key]:
                    raise RuntimeError(f"Baseline repeat differs in {key}")
            for key in ("joint_rmse_rad_full_trace", "root_position_rmse_m_before_failure"):
                if abs(result[key] - original[key]) > 1e-7:
                    raise RuntimeError(f"Baseline repeat differs in {key}")
        report["variants"].append(dict(variant=variant, edits=edits, evaluation=result))
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Completed deployment diagnostic: {variant}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--original_run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deploy_root", type=Path, default=Path("/home/yanbo/work/code/archon/a3_deploy"))
    args = parser.parse_args()
    diagnose(args.bundle.resolve(), args.original_run.resolve(), args.deploy_root.resolve(), args.output.resolve())
