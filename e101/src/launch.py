"""Train four logical batches using two or four physical GPUs."""
from datetime import datetime
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

src = Path(__file__).resolve().parent
world = int(os.getenv("NPROC_PER_NODE", "2"))
if world not in (2, 4):
    raise SystemExit("NPROC_PER_NODE must be 2 or 4")
data = Path(os.getenv("DATA_PATH", src.parents[2]/"data/fineweb10B-gpt2")).resolve()
default_run = src.parents[1]/"runs"/src.name/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
run = Path(os.environ.get("RUN_DIR", default_run)).resolve()
if run.is_relative_to(src):
    raise SystemExit("RUN_DIR must be outside the source tree")
run.mkdir(parents=True, exist_ok=False)
shutil.copytree(src,run/"source",ignore=shutil.ignore_patterns("__pycache__","target"))
recipe = json.loads((src/"recipe.json").read_text())
env = os.environ.copy()
for key,value in recipe.items():
    env.setdefault(key,value)
cache = Path.home()/".cache/tuyouhua"
env.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(world))))
env.setdefault("OMP_NUM_THREADS","4")
env.setdefault("TORCHINDUCTOR_COMPILE_THREADS","4")
env.setdefault("TIKTOKEN_CACHE_DIR","/tmp/data-gym-cache")
env.update(LD_LIBRARY_PATH=f"{cache}/compat13/unpacked/usr/local/cuda-13.0/compat:/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:"+env.get("LD_LIBRARY_PATH",""),
           PYTHONPATH=f"{cache}/anvil-fa3:"+env.get("PYTHONPATH",""),
           OUT_DIR=str(run),DATA_PATH=str(data),TRAIN_FILES=str(data/"fineweb_train_*.bin"),VAL_FILES=str(data/"fineweb_val_000000.bin"),
           PYTHONUNBUFFERED="1",NCCL_DEBUG="WARN")
(run/"config.json").write_text(json.dumps({k:env[k] for k in [*recipe,"TRAIN_FILES","VAL_FILES"]}|{"world_size": world},indent=2))
print(run, flush=True)
with (run/"console.txt").open("w") as out:
    proc=subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc-per-node={world}",str(run/"source/train_gpt.py")],
                        cwd=run,env=env,stdout=out,stderr=subprocess.STDOUT)
(run/"exit-code.txt").write_text(str(proc.returncode)+"\n")
raise SystemExit(proc.returncode)
