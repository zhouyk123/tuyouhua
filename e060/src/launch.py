"""Launch the native two-GPU course trial in a fresh run directory."""
from datetime import datetime
from pathlib import Path
import json, os, subprocess, sys, shutil
src=Path(__file__).resolve().parent
run=src.parents[1]/'runs'/src.name/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
run.mkdir(parents=True)
shutil.copytree(src,run/'source',ignore=shutil.ignore_patterns('__pycache__'))
env=dict(os.environ)
env.setdefault('CUDA_VISIBLE_DEVICES','0,1')
env.setdefault('TRAIN_SEED','42')
env.setdefault('OMP_NUM_THREADS','4')
env.setdefault('TORCHINDUCTOR_COMPILE_THREADS','4')
env.setdefault('DATA_PATH',str(src.parents[2]/'data/fineweb10B-gpt2'))
env['PYTHONFAULTHANDLER']='1'
compat = Path.home()/'.cache/tuyouhua/compat13/unpacked/usr/local/cuda-13.0/compat'
env['LD_LIBRARY_PATH']=f"{compat}:/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:"+env.get('LD_LIBRARY_PATH','')
env['PYTHONUNBUFFERED']='1'
env['NCCL_DEBUG']='WARN'
env.setdefault("NUM_SCHEDULED_ITERATIONS","1536")
env.setdefault("CHECKS","")
env.setdefault("E055_EARLY_MTP","0")
env.setdefault("RETR_SHARDS","103")
env.setdefault("RETR_BITS","25")
recipe = dict(main_steps=int(env.get("NUM_SCHEDULED_ITERATIONS",2064)),seed=int(env["TRAIN_SEED"]),
              checks=env.get("CHECKS","1850,2000,2080"),data=env["DATA_PATH"],
              retrieval_shards=int(env["RETR_SHARDS"]), retrieval_bits=int(env["RETR_BITS"]),
              early_mtp=env.get("E055_EARLY_MTP","0") == "1", gpus=2, start="random", warmup="synthetic", validation_tokens=10_000_000)
(run/"config.json").write_text(json.dumps(recipe,indent=2))
print(run,flush=True)
with (run/'training.txt').open('w') as log:
    status=subprocess.call([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2',str(run/'source/train_gpt.py')],cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT)
sys.exit(status)
