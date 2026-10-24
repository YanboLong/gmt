"""Evaluate one checkpoint on a saved, fixed deployment motion suite (CPU only)."""

import argparse
import json
from pathlib import Path

from evaluate_deploy import evaluate
from export_deploy import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deploy_root", type=Path, default=Path("/home/yanbo/work/code/archon/a3_deploy"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    suite = json.loads(args.suite.read_text())
    report = dict(
        checkpoint=str(args.checkpoint.resolve()),
        suite=str(args.suite.resolve()),
        selection=suite["selection"],
        protocol="Reference-state initialization, no heading realignment, original a3_deploy MuJoCo model",
        motions=[],
    )
    for motion in suite["motions"]:
        name = motion["name"]
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Suite names must be individual directory names")
        bundle, run = output / (name + "_bundle"), output / name
        export(args.checkpoint.resolve(), Path(motion["motion_file"]), args.deploy_root.resolve(), bundle)
        evaluate(bundle, args.deploy_root.resolve(), run, "reference")
        result = json.loads((run / "evaluation.json").read_text())
        result["name"] = name
        report["motions"].append(result)
        report["completed"] = sum(row["completed"] for row in report["motions"])
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Deployment suite: {len(report['motions'])}/{len(suite['motions'])} clips evaluated", flush=True)


if __name__ == "__main__":
    main()
