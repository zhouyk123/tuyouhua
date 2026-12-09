#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
steps=${1:-100}
case "$steps" in 100|500) ;; *) echo "Usage: bash cases/run.sh [100|500]" >&2; exit 2 ;; esac
data=$(cd "${FINEWEB_DIR:-$root/data/fineweb10B}" && pwd)
mkdir -p "$root/runs"
run=$(mktemp -d "$root/runs/case-$steps-XXXXXX")
echo "Output: $run"
export OMP_NUM_THREADS=2 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR="$run/compile"
py=${PYTHON:-python}
"$py" -m torch.distributed.run --standalone --nproc-per-node=4 "$root/src/formal.py" \
  --micro 24 --steps "$steps" --data "$data" --output "$run/result.json" 2>&1 | tee "$run/training.txt"
"$py" "$root/cases/compare.py" "$steps" "$run/training.txt" | tee "$run/comparison.txt"
