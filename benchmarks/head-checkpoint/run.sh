#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../.." && pwd)
data=$(cd "${FINEWEB_DIR:-$root/data/fineweb10B}" && pwd)
run="$root/runs/${1:?supply a unique benchmark name}"
mkdir -p "$root/runs"
mkdir "$run"
cp "$src"/*.py "$run/"
cd "$run"
export OMP_NUM_THREADS=2 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1
for mode in on off; do
 export TORCHINDUCTOR_CACHE_DIR="$run/compile-$mode"
 "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node=4 formal.py --micro 24 --steps 120 --checkpoint-head "$mode" --data "$data" --output "$mode.json" 2>&1 | tee "$mode.log"
done
