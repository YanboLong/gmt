"""Checkpoint RKNN export in a separate CPU process; never import Toolkit2 in training."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[4]
DSW_RKNN_PYTHON = Path("/mnt/workspace/yanbo/miniconda3/envs/rknn/bin/python")


def rknn_python() -> Path:
    """Honor an explicit converter environment, including marker-free DLC copies."""
    if configured := os.environ.get("GMT_RKNN_PYTHON"):
        python = Path(configured).expanduser()
        if not python.is_absolute():
            raise ValueError("GMT_RKNN_PYTHON must be an absolute Python executable path")
        return python
    if (REPOSITORY / ".dsw-runtime.json").is_file():
        return DSW_RKNN_PYTHON
    return REPOSITORY / ".venv-rknn/bin/python"


def export_checkpoint_rknn(models: dict[str, Path], checkpoint: str | Path) -> dict | None:
    """Publish the latest RKNN for each role after every model passes conversion.

    ``models`` maps stable names (e.g. policy.rknn) to ONNX files exported by
    this save, never a directory glob that could pick up stale checkpoints.
    On failure the checkpoint, ONNX and last validated RKNN remain available.
    """
    from whole_body_tracking.utils.checkpoint_paths import model_path, run_directory
    checkpoint = model_path(checkpoint).resolve()
    directory = run_directory(checkpoint) / "exported"
    log_path = directory / "rknn_export.log"
    started = time.monotonic()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            log.write(f"Checkpoint: {checkpoint}\n")
            log.flush()
            python = rknn_python()
            converter = REPOSITORY / "tools/convert_onnx_to_rknn.py"
            if not python.is_file():
                raise RuntimeError(
                    f"Missing RKNN environment at {python}; "
                    f"run: python {REPOSITORY / 'tools/setup_rknn.py'} "
                    "(see docs/rknn_export.md for Conda environment creation on DSW)"
                )
            log.write(f"RKNN Python: {python}\n")
            log.flush()
            if not models or any(Path(name).name != name or not name.endswith(".rknn") for name in models):
                raise ValueError("Expected stable RKNN filenames mapped to the ONNX files from this checkpoint")
            env = dict(os.environ)
            for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
                env.pop(name, None)
            env.update(
                CUDA_VISIBLE_DEVICES="",
                PYTHONNOUSERSITE="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                NUMEXPR_NUM_THREADS="1",
            )
            # Keep all roles on their previous version if any conversion fails.
            with tempfile.TemporaryDirectory(prefix=".rknn-", dir=directory) as temporary:
                staging = Path(temporary)
                reports = {}
                print(f"[RKNN] {checkpoint.name}: converting {len(models)} model(s) on CPU...", flush=True)
                for filename, source in models.items():
                    destination = staging / filename
                    subprocess.run(
                        [str(python), "-I", str(converter), str(Path(source).resolve()), "--output", str(destination)],
                        cwd=staging,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=600,
                    )
                    reports[filename] = json.loads(destination.with_suffix(".rknn.json").read_text())
                    if not destination.is_file():
                        raise RuntimeError(f"Converter did not produce {filename}")
                manifest = {
                    "checkpoint": str(checkpoint),
                    "python": str(python),
                    "models": reports,
                    "elapsed_s": time.monotonic() - started,
                }
                manifest_path = staging / "rknn_manifest.json"
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                # Each replace is atomic. No versioned RKNN files are created.
                for filename in models:
                    (staging / filename).replace(directory / filename)
                manifest_path.replace(directory / manifest_path.name)
        print(f"[RKNN] Updated {', '.join(models)} ({manifest['elapsed_s']:.1f}s); details: {log_path}", flush=True)
        return manifest
    except Exception as exc:
        try:
            with log_path.open("a") as log:
                log.write(f"\nERROR: {exc}\n")
        except OSError:
            pass  # Report to the training console even if the log disk is full.
        print(f"[WARN] RKNN export failed; PT/ONNX saved, previous RKNN retained. {exc}. Log: {log_path}", flush=True)
        return None
