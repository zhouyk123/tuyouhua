#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd .. && pwd)
name=${1:?}
if ! mkdir lock; then exit 0; fi
echo "$name" > lock/name
deps="$root/e054-env"
for attempt in {1..180}; do [[ -f "$deps/READY" ]] && break; sleep 5; done
test -f "$deps/READY"
export PYTHONPATH="$deps/py:$deps"
export TIKTOKEN_CACHE_DIR="$deps/tik"
export CUDA_HOME=/usr/local/cuda
export TORCHINDUCTOR_CACHE_DIR="$root/e054-inductor"
export TRITON_CACHE_DIR="$root/e054-triton"
export OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$deps/py/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
for lib in "$deps"/py/nvidia/*/lib; do export LD_LIBRARY_PATH="$lib:$LD_LIBRARY_PATH"; done
nvidia-smi --query-gpu=index,name,driver_version --format=csv
python3.12 -c 'import torch, triton, anvil_fa3; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(),flush=True); assert torch.cuda.device_count() == 4'
data="$root/../../public/fineweb10B"
python3.12 launch.py --run-dir "$root/runs/$name-formal" --data "$data"
