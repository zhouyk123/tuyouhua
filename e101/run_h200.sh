#!/usr/bin/env bash
# Single-node entry point. Run once in the activated e088 environment.
set -euo pipefail
if [[ $# != 1 || ( $1 != 710 && $1 != 760 ) ]]; then
    echo "Usage: bash e101/run_h200.sh {710|760}" >&2
    exit 2
fi
steps=$1
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export DATA_PATH="${DATA_PATH:-/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B}"
export RUN_DIR="${RUN_DIR:-$here/../runs/e101/h200-$steps-$(date +%Y%m%d-%H%M%S)-$$}"
if [[ -e $RUN_DIR ]]; then
    echo "RUN_DIR already exists: $RUN_DIR" >&2
    exit 1
fi
export PYTHON="${PYTHON:-python3.12}"
export TIKTOKEN_CACHE_DIR="${TIKTOKEN_CACHE_DIR:-/tmp/data-gym-cache}"
export NPROC_PER_NODE=4 NUM_SCHEDULED_ITERATIONS=$((steps-10))
export HINT_STEPS=180,440,590 TRAIN_SEED=2 AI_BUILD_THREADS=16
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
cache="$HOME/.cache/tuyouhua"
runtime=$("$PYTHON" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$cache/compat13/unpacked/usr/local/cuda-13.0/compat:$runtime/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$cache/anvil-fa3:${PYTHONPATH:-}"
echo "e101 steps=$steps main=$NUM_SCHEDULED_ITERATIONS extension=10 GPUs=$NPROC_PER_NODE hints=$HINT_STEPS"
echo "RUN_DIR=$RUN_DIR"
PYTHONPATH="$here/src:$PYTHONPATH" "$PYTHON" - "$here" <<'PY'
import json, os, sys
from pathlib import Path
import torch
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(devices) != 4 or not all("H200" in name for name in devices):
    raise SystemExit(f"Expected four visible H200 GPUs, found {devices}")
import anvil_fa3, exact_match, tiktoken
tiktoken.get_encoding("gpt2")
data = Path(os.environ["DATA_PATH"])
if not (data/"fineweb_val_000000.bin").is_file() or len(list(data.glob("fineweb_train_*.bin"))) != 103:
    raise SystemExit(f"Check DATA_PATH: {data}")
recipe = json.loads((Path(sys.argv[1])/"src/recipe.json").read_text())
conflicts = [k for k,v in recipe.items() if k != "NUM_SCHEDULED_ITERATIONS" and os.getenv(k,v) != v]
if conflicts:
    raise SystemExit(f"Unset conflicting overrides from earlier runs: {conflicts}")
PY
"$PYTHON" "$here/src/launch.py"
cp "$here/run_h200.sh" "$here/replay.sh" "$here/course_log.py" "$RUN_DIR/"
# Preserve the independent replay even if a training stream differs.
bash "$RUN_DIR/replay.sh" | tee "$RUN_DIR/replay.log"
"$PYTHON" "$here/compare.py" "$RUN_DIR" | tee "$RUN_DIR/comparison.txt"
"$PYTHON" "$RUN_DIR/course_log.py" "$RUN_DIR" "$RUN_DIR/submission/training.txt"
echo "Course log: $RUN_DIR/submission/training.txt"
