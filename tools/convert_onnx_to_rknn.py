#!/usr/bin/env python3
"""Convert GMT/SONIC/SuperMimic ONNX files to non-INT8 RK3588 models.

Full graphs are reduced to actions; unused embedded motion lookup outputs and
time_step are excluded. Original ONNX files and runtime YAML are not edited.
Adapted from a3_deploy/tools/convert_onnx_to_rknn.py, with no runtime dependency
on that repository. Install dependencies with GMT's tools/setup_rknn.py.
"""

import argparse
import hashlib
import json
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

TOOLKIT_VERSION = "2.3.2"


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def prepare(source, dest):
    model = onnx.load(str(source))
    outputs = {v.name for v in model.graph.output}
    output = next(
        (
            name
            for name in ("actions", "action", "motion_token", "terrain_token", "encoded_tokens", "cmd_recon")
            if name in outputs
        ),
        None,
    )
    if output not in outputs:
        raise ValueError(f"{source}: expected policy action, token or motion reconstruction output")
    # Follow the selected output's dependencies, rather than fixing time_step
    # to a constant or accidentally changing the policy's computation.
    needed = {output}
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            needed.update(node.input)
    inputs = [v.name for v in model.graph.input if v.name in needed]
    allowed = (
        {"obs"},
        {"observations"},
        {"cmd_flat"},
        {"proprio_flat", "motion_token"},
        {"obs_dict"},
        {"motion_token"},
        {"projected_map", "query_pose"},
        {"proprio_flat", "cmd_flat", "projected_map", "query_pose"},
        {"proprio_flat", "motion_token", "terrain_token"},
    )
    if set(inputs) not in allowed:
        raise ValueError(f"{source}: unsupported policy input interface: {inputs}")
    for value in model.graph.input:
        if value.name not in inputs:
            continue
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        # Infer widths: other robots/history lengths and SuperMimic differ.
        if value.name == "projected_map":
            valid_shape = len(shape) == 4 and shape[0] == 1 and shape[1] == 2 and min(shape[2:]) > 1
        elif value.name == "query_pose":
            valid_shape = shape == [1, 7]
        else:
            valid_shape = len(shape) == 2 and shape[0] == 1 and shape[1] > 0
        if tensor.elem_type != onnx.TensorProto.FLOAT or not valid_shape:
            raise ValueError(f"{source}: expected static float32 {value.name}[1,N], got {shape}")
    reduced = onnx.utils.Extractor(model).extract_model(inputs, [output])
    onnx.helper.set_model_props(reduced, {p.key: p.value for p in model.metadata_props})
    onnx.checker.check_model(reduced)
    onnx.save(reduced, str(dest))
    original, prepared = session(source), session(dest)
    result_shape = prepared.get_outputs()[0].shape
    if len(result_shape) != 2 or result_shape[0] != 1 or not isinstance(result_shape[1], int) or result_shape[1] <= 0:
        raise ValueError(f"{source}: unexpected {output} shape {result_shape}")
    return original, prepared, output


def samples_for(prepared, input_file):
    shapes = {v.name: tuple(v.shape) for v in prepared.get_inputs()}
    if input_file:
        with np.load(input_file, allow_pickle=False) as data:
            if set(data.files) != set(shapes):
                raise ValueError(f"{input_file}: expected tensor keys {list(shapes)}")
            sample = {name: np.asarray(data[name], dtype=np.float32) for name in shapes}
        for name, shape in shapes.items():
            if sample[name].shape != shape or not np.isfinite(sample[name]).all():
                raise ValueError(f"{input_file}: invalid tensor {name}, expected {shape}")
        return [sample], "provided_tensors"
    # These are reproducible smoke inputs, not recorded motion/robot states.
    rng = np.random.default_rng(42)
    samples = [{name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}]
    for scale in (0.1, 0.5, 1.0, 2.0):
        samples.append(
            {name: (rng.standard_normal(shape) * scale).astype(np.float32) for name, shape in shapes.items()}
        )
    # The SONIC 035 encoder selector must be 1 (A3-fast), not random.
    for sample in samples:
        if shapes.get("obs_dict") == (1, 1281):
            sample["obs_dict"][0, 0] = 1.0
        if "projected_map" in shapes:
            # Valid observed-camera maps, including partial visibility. The
            # generic random tensors otherwise make confidence negative.
            value = sample["projected_map"]
            value[:, 1] = (value[:, 1] > 0).astype(np.float32)
            value[:, 0] = (-0.9 + 0.1 * value[:, 0]) * value[:, 1]
        if "query_pose" in shapes:
            value = sample["query_pose"]
            yaw = value[:, 5].copy() * 0.1
            value[:, :3] *= 0.1
            value[:, 3:5] = 0
            value[:, 5], value[:, 6] = np.sin(yaw / 2), np.cos(yaw / 2)
    return samples, "synthetic_smoke_only"


def compare(actual, expected, atol, rtol):
    actual = np.asarray(actual)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"invalid output: shape {actual.shape}, expected {expected.shape}")
    delta = np.abs(actual - expected)
    return {
        "passed": bool(np.allclose(actual, expected, atol=atol, rtol=rtol)),
        "max_absolute_error": float(delta.max()),
        "mean_absolute_error": float(delta.mean()),
    }


def check(ret, operation):
    if ret != 0:
        raise RuntimeError(f"{operation} failed: {ret}")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(source, out_dir, args, rknn_class):
    started = time.monotonic()
    source_hash = sha256(source)
    destination = args.output or (out_dir / (source.stem + ".rknn"))
    if not args.prepare_only and not args.overwrite and destination.exists():
        raise FileExistsError(f"{destination}: output exists; choose --output-dir or --overwrite")
    # The extracted graph exists only while converting. Stage the RKNN on the
    # destination filesystem and publish it only after numerical checks pass.
    temporary_parent = destination.parent if rknn_class else None
    with tempfile.TemporaryDirectory(prefix="policy-", dir=temporary_parent) as temporary:
        work = Path(temporary)
        deploy = work / "prepared.onnx"
        original, prepared, output = prepare(source, deploy)
        input_file = args.inputs_dir / (source.stem + ".npz") if args.inputs_dir else None
        samples, sample_kind = samples_for(prepared, input_file)
        expected = []
        for i, data in enumerate(samples):
            original_data = dict(data)
            for v in original.get_inputs():
                if v.name == "time_step":
                    original_data[v.name] = np.full(v.shape, i, dtype=np.float32)
                elif v.name not in original_data:
                    raise ValueError(f"unexpected original input {v.name}")
            value = prepared.run([output], data)[0]
            result = compare(value, original.run([output], original_data)[0], 1e-5, 1e-5)
            if not result["passed"]:
                raise ValueError("ONNX subgraph does not match original output")
            expected.append(value)
        order = [v.name for v in prepared.get_inputs()]
        if rknn_class:
            rknn = rknn_class(verbose=args.verbose)
            try:
                compiler_options = {"target_platform": "rk3588"}
                if order == ["observations"]:
                    # Toolkit2 2.3.2 crashes in this fusion for SuperMimic's
                    # [1,10,99] / [99] normalization when the mean is still zero
                    # (e.g. an initial checkpoint). Keep the original operators.
                    compiler_options["disable_rules"] = ["remove_reshape_after_div"]
                check(rknn.config(**compiler_options), "config")
                check(rknn.load_onnx(model=str(deploy)), "load_onnx")
                check(rknn.build(do_quantization=False), "build")
                check(rknn.export_rknn(str(work / destination.name)), "export_rknn")
                check(rknn.init_runtime(), "init_runtime (PC simulator)")
                comparisons = []
                token_output = output == "encoded_tokens"
                atol, rtol = (args.token_atol, 0.0) if token_output else (args.atol, args.rtol)
                for data, reference in zip(samples, expected, strict=True):
                    values = rknn.inference(inputs=[data[n] for n in order], data_format=["nchw"] * len(order))
                    if values is None or len(values) != 1:
                        raise ValueError("expected exactly one RKNN output")
                    comparisons.append(compare(values[0], reference, atol, rtol))
                passed = all(c["passed"] for c in comparisons)
                max_error = max(c["max_absolute_error"] for c in comparisons)
                print(
                    f"[compare] {source.name}: samples={len(samples)} ({sample_kind}), "
                    f"max_abs={max_error:.9g}, atol={atol}, rtol={rtol}, "
                    f"passed={passed}",
                    flush=True,
                )
                if not passed:
                    raise ValueError(f"{source.name}: RKNN comparison failed; existing output unchanged")
            finally:
                rknn.release()
            if sha256(source) != source_hash:
                raise ValueError("Source ONNX changed during conversion; existing output unchanged")
            report = {
                "source": str(source),
                "source_sha256": source_hash,
                "rknn_sha256": sha256(work / destination.name),
                "toolkit_version": TOOLKIT_VERSION,
                "target_platform": "rk3588",
                "do_quantization": False,
                "compiler_options": compiler_options,
                "validation": sample_kind,
                "validation_cases": len(samples),
                "comparisons": comparisons,
                "atol": atol,
                "rtol": rtol,
                "inputs": {v.name: v.shape for v in prepared.get_inputs()},
                "output": output,
                "output_shape": prepared.get_outputs()[0].shape,
                "elapsed_s": time.monotonic() - started,
            }
            report_path = destination.with_suffix(".rknn.json")
            (work / report_path.name).write_text(json.dumps(report, indent=2) + "\n")
            (work / destination.name).replace(destination)
            (work / report_path.name).replace(report_path)
    print(
        f"[done] {source.name}: inputs={order}, output={output}, "
        f"RKNN={destination if rknn_class else 'validation only; no output files'}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="single ONNX or directory (non-recursive)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output", type=Path, help="exact destination for a single ONNX file")
    parser.add_argument("--check-install", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="validate ONNX subgraph in temporary storage; no output files or Toolkit2 required",
    )
    parser.add_argument("--inputs-dir", type=Path, help="optional per-model <stem>.npz of exact input tensors")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument(
        "--token-atol",
        type=float,
        default=0.0625,
        help="SONIC discrete FSQ token tolerance (one 1/16 cell); decoder actions still use --atol/--rtol",
    )
    args = parser.parse_args()
    if args.check_install:
        load_toolkit()
        print(f"RKNN Toolkit2 {TOOLKIT_VERSION} import OK")
        return 0
    if args.source is None:
        parser.error("source is required")
    source = args.source.expanduser().resolve()
    models = sorted(source.glob("*.onnx")) if source.is_dir() else [source]
    if not models or any(not p.is_file() or p.suffix != ".onnx" for p in models):
        parser.error("source must be an ONNX file or directory containing ONNX files")
    if args.output and (source.is_dir() or args.output_dir):
        parser.error("--output requires a single source file and cannot be used with --output-dir")
    if args.output:
        args.output = args.output.expanduser().resolve()
        if args.output.suffix != ".rknn":
            parser.error("--output must end in .rknn")
    if not np.isfinite([args.atol, args.rtol, args.token_atol]).all() or min(args.atol, args.rtol, args.token_atol) < 0:
        parser.error("tolerances must be finite and nonnegative")
    source_dir = source if source.is_dir() else source.parent
    default_output = (source_dir.parent if source_dir.name == "onnx" else source_dir) / "rknn"
    out_dir = (args.output_dir or default_output).expanduser().resolve()
    if args.output:
        out_dir = args.output.parent
    if not args.prepare_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    if args.inputs_dir:
        args.inputs_dir = args.inputs_dir.expanduser().resolve()
    rknn_class = None
    if not args.prepare_only:
        rknn_class = load_toolkit()
    print(
        f"[models] {len(models)}, output={out_dir if not args.prepare_only else 'none (validation only)'}", flush=True
    )
    for model in models:
        print(f"[convert] {model}", flush=True)
        convert(model, out_dir, args, rknn_class)
    if not args.prepare_only:
        print("PC comparisons are not board accuracy/latency or closed-loop acceptance.", flush=True)
    return 0


def load_toolkit():
    if version("rknn-toolkit2").split("+")[0] != TOOLKIT_VERSION:
        raise RuntimeError(f"Use rknn-toolkit2=={TOOLKIT_VERSION} to match the deployment runtime")
    from rknn.api import RKNN

    return RKNN


if __name__ == "__main__":
    raise SystemExit(main())
