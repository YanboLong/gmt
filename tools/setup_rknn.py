"""Install the CPU converter in the local venv or the persistent DSW Conda environment."""

import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DSW_ENVIRONMENT = Path("/mnt/workspace/yanbo/miniconda3/envs/rknn")


def main():
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux" or platform.machine() != "x86_64":
        raise SystemExit("RKNN conversion setup requires Linux x86_64 and Python 3.12 (the GMT training host).")
    if (ROOT / ".dsw-runtime.json").is_file():
        destination = DSW_ENVIRONMENT
        if not (destination / "conda-meta").is_dir() or not (destination / "bin/python").is_file():
            raise SystemExit(
                "Create the DSW conversion environment first:\n"
                f"/mnt/workspace/yanbo/miniconda3/bin/conda create -y -p {destination} python=3.12 pip"
            )
    else:
        destination = ROOT / ".venv-rknn"
        venv.EnvBuilder(with_pip=True).create(destination)
    python = str(destination / "bin/python")
    env = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1")
    subprocess.run(
        # Fetch only the CPU wheel here; resolve all dependencies from the normal
        # package index in the following command, not the slower Torch index.
        [python, "-m", "pip", "install", "--no-deps", "torch==2.4.0+cpu",
         "--index-url", "https://download.pytorch.org/whl/cpu"],
        env=env,
        check=True,
    )
    subprocess.run(
        [python, "-m", "pip", "install", "-r", str(ROOT / "tools/requirements-rknn.txt")], env=env, check=True
    )
    subprocess.run([python, "-m", "pip", "check"], env=env, check=True)
    subprocess.run([python, "-I", str(ROOT / "tools/convert_onnx_to_rknn.py"), "--check-install"], env=env, check=True)
    print(f"RKNN converter ready: {python}. Keep using the training environment for scripts/train.py.")


if __name__ == "__main__":
    main()
