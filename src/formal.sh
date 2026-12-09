#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$src")
data=$(cd "${FINEWEB_DIR:-$root/data/fineweb10B}" && pwd)
mkdir -p "$root/runs"
run="$root/runs/${1:?supply a unique run name}"
mkdir "$run"
cp "$src"/{formal.py,formal.sh,bench.py,model.py,check.py,infer.py} "$run/"
cd "$run"
py="${PYTHON:-python}"

export OMP_NUM_THREADS=2 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR="$run/compile"
exec > >(tee training.txt) 2>&1
echo "Title: Shallow 527M bigram/trigram memory + Muon on four H200 GPUs"
echo "Description:"
echo "  Model: Random initialization, 12 layers, width 1024, 8 heads, 526576642 parameters"
echo "  Data: FineWeb sample-10BT with GPT-2 tokens, training context 1024 for steps 1-1000 then 2048, validation context 2048 on 10420224 target tokens"
echo "  Params: Four-rank BF16 DDP, microbatch 48 then 24, accumulation 1, 196608 tokens/update, Muon + AdamW, seed 42, 4400 steps, head peak lr 0.001, cooldown after 2000, target 3.28"
printf 'Command: bash %q %q\n' "$src/formal.sh" "$1"
printf 'Trainer: %q -m torch.distributed.run --standalone --nproc-per-node=4 -- formal.py --micro 24 --steps 4400 --save-model --data %q --output result.json\n' "$py" "$data"
nvidia-smi
echo "[Code]"
"$py" - <<'SOURCE'
import json
from pathlib import Path
for filename in ("formal.py", "bench.py", "model.py", "infer.py", "check.py", "formal.sh"):
    print(json.dumps(dict(path=filename, contents=Path(filename).read_text())))
SOURCE
echo "[Training]"
cp -R "$root/tokenizer" "$run/tokenizer"
"$py" check.py
"$py" -m torch.distributed.run --standalone --nproc-per-node=4 -- formal.py --micro 24 --steps 4400 --save-model --data "$data" --output result.json
