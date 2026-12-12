"""Activate the course's offline binary dependencies before any torch import."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


COURSE = Path("/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public")
SHARED_RUNTIME = COURSE / "submissions/lgw/.runtime-anvil2-torch210-cu128-fa3-64c1e6d1-v1"


def activate(runtime=None):
    runtime = Path(os.environ.get("SPEEDRUN_RUNTIME", runtime or SHARED_RUNTIME)).resolve()
    if os.environ.get("SPEEDRUN_RUNTIME_ACTIVE") == str(runtime):
        return
    if not (runtime / "py/torch").is_dir():
        raise FileNotFoundError(f"Missing offline PyTorch runtime: {runtime}")
    libs = [str(p) for p in sorted((runtime / "py/nvidia").glob("*/lib"), reverse=True)]
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True)
    if driver.split(".")[0] in {"535", "570"}:
        libs.insert(0, str(runtime / "compat"))
    for name, paths in (("LD_LIBRARY_PATH", libs), ("PYTHONPATH", [str(runtime / "fa3"), str(runtime / "py")])):
        if os.environ.get(name):
            paths.append(os.environ[name])
        os.environ[name] = os.pathsep.join(paths)
    os.environ.update(SPEEDRUN_RUNTIME_ACTIVE=str(runtime), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    bundled = runtime / "cpython/bin/python3.12"
    py = os.environ.get("SPEEDRUN_PYTHON") or (str(bundled) if bundled.is_file() else shutil.which("python3.12"))
    if not py:
        managed = COURSE / "submissions/aaa/run-029/runtime/managed-cpython-3.12.16/bin/python3.12"
        if managed.is_file():
            py = str(managed)
    if not py:
        raise RuntimeError("A Python 3.12 interpreter is required by the offline runtime")
    os.execv(py, [py, *sys.argv])
