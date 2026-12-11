"""Fresh native two-GPU run of the ported copy-head and count-chain comparison."""
from datetime import datetime
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

experiment = Path(__file__).resolve().parent
src = experiment / "src"
data = Path(os.getenv("DATA_PATH", experiment.parent/"data/fineweb10B")).resolve()
run = (Path(os.environ["RUN_DIR"]) if os.environ.get("RUN_DIR") else
       experiment.parent/"runs"/"e064"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")).resolve()
if run.is_relative_to(experiment):
    raise SystemExit("RUN_DIR must be outside the e064 source directory")
if not any((src/"exact_match").glob("exact_match*.so")):
    raise SystemExit("Build the index extension with bash e064/src/build_index.sh first")
run.mkdir(parents=True, exist_ok=False)
shutil.copytree(src,run/"source",ignore=shutil.ignore_patterns("__pycache__","target"))
shutil.copy2(__file__, run/"source"/"release_launcher.py")
recipe = json.loads((src/"recipe.json").read_text())
env = os.environ.copy()
for key,value in recipe.items():
    env.setdefault(key,value)
cache = Path.home()/".cache/tuyouhua"
env.setdefault("CUDA_VISIBLE_DEVICES","0,1")
env.setdefault("OMP_NUM_THREADS","4")
env.setdefault("TORCHINDUCTOR_COMPILE_THREADS","4")
env.setdefault("TIKTOKEN_CACHE_DIR","/tmp/data-gym-cache")
env.update(LD_LIBRARY_PATH=f"{cache}/compat13/unpacked/usr/local/cuda-13.0/compat:/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:"+env.get("LD_LIBRARY_PATH",""),
           PYTHONPATH=f"{cache}/anvil-fa3:"+env.get("PYTHONPATH",""),
           OUT_DIR=str(run),DATA_PATH=str(data),TRAIN_FILES=str(data/"fineweb_train_*.bin"),VAL_FILES=str(data/"fineweb_val_000000.bin"),
           PYTHONUNBUFFERED="1",NCCL_DEBUG="WARN")
(run/"config.json").write_text(json.dumps({k:env[k] for k in [*recipe,"TRAIN_FILES","VAL_FILES"]}|{"world_size":2},indent=2))
print(run, flush=True)
with (run/"console.txt").open("w") as out:
    proc=subprocess.run([sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",str(run/"source/train_gpt.py")],
                        cwd=run,env=env,stdout=out,stderr=subprocess.STDOUT)
(run/"exit-code.txt").write_text(str(proc.returncode)+"\n")
raise SystemExit(proc.returncode)
