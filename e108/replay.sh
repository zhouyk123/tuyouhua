#!/usr/bin/env bash
set -euo pipefail
: "${RUN_DIR:?set RUN_DIR}" "${DATA_PATH:?set DATA_PATH}"
py="${PYTHON:-python3.12}"
export PYTHONPATH="$HOME/.cache/tuyouhua/anvil-fa3:${PYTHONPATH:-}"
runtime=$("$py" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$HOME/.cache/tuyouhua/compat13/unpacked/usr/local/cuda-13.0/compat:$runtime/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
"$py" -u "$RUN_DIR/source/infer.py" --model-dir "$RUN_DIR/model" \
  --data "$DATA_PATH" --val-file "$DATA_PATH/fineweb_val_000000.bin" \
  --prompt "Once upon a time" --max-new-tokens 1 --report "$RUN_DIR/replay.json"
