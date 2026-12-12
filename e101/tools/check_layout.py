"""CPU check of packing, label, candidate and n-gram order. Run outside training."""
from __future__ import annotations
from pathlib import Path
import numpy as np, torch, os, glob, zlib, json, sys
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(root))
os.environ.update(json.loads((root/'recipe.json').read_text()),WORLD_SIZE='4')
from track_1_short import data
from track_1_short.config import *
from track_1_short.schedule import TrainingSchedule
from track_1_short.model.prefix_prediction import build_prefix_table_bucket
from track_1_short.sampled_softmax import CandidateBuilder, candidate_count_at
from track_1_short.token_norm import NORM_MAP, build_norm_map
NORM_MAP.copy_(torch.from_numpy(build_norm_map()))
n=int(sys.argv[1])
if n not in (700,750): raise ValueError('Pass the main step count, 700 or 750')
sched=TrainingSchedule(TRAINING_STAGES,n,10,torch.device('cpu'),LR_COOLDOWN_FRAC,SPLIT_EMBED_STAGE,WS_POST_YARN_EXT)
pref=build_prefix_table_bucket(50304,0,1).numpy()
pattern=str(Path(os.environ['DATA_PATH'])/'fineweb_train_*.bin')
shards={name:torch.from_numpy(np.memmap(name,mode='c',dtype='<u2',offset=1024)) for name in sorted(glob.glob(pattern))[:2]}
data._load_data_shard=lambda file,*args:shards[str(file)]
data.Shard.load_async=lambda file,world,*args: lambda:data.Shard(shards[str(file)],world)
data.dist.get_rank=lambda:rank
data.dist.get_world_size=lambda:world
def construct(world_count):
 global rank,world
 world=world_count
 result=[]
 for rank in range(world):
  gen=data.distributed_data_generator(pattern,131072,896,SimpleNamespace(upload=lambda *x:x),want_shard=lambda j:j<2)
  result.append((gen,next(gen)))
 return result
layouts=[construct(2),construct(4)]
digests=[[dict(inputs=0,targets=0,candidates=0,ngram=0) for j in range(4)] for layout in layouts]
pools=[[CandidateBuilder(50304,18432,32768) for j in range(4)] for layout in layouts]
for group in pools:
 for slot,b in enumerate(group):b.reset(slot,4)
for step in range(n+10):
 stage=sched.lookup(step)[0];p=candidate_count_at(sched,step)
 for layout,crc,builders in zip(layouts,digests,pools):
  pieces=4//len(layout)
  for r,(gen,first) in enumerate(layout):
   batch=first if step==0 else gen.send((131072,stage.train_max_seq_len))
   for j in range(pieces):
    pos=r*pieces+j;sl=slice(32768*j,32768*(j+1));x=batch.inputs_cpu[sl].astype(np.uint16);y=batch.targets_cpu[sl].numpy()
    fields=dict(inputs=x,targets=y,ngram=batch.ngram_ids_cpu.reshape(2,-1)[:,sl].copy())
    if p:
     c,idx,_=builders[pos].build(p,y,pref,any(stage.prefix_weights));assert np.array_equal(c[idx],y)
     fields['candidates']=c
    for k,f in fields.items():crc[pos][k]=zlib.crc32(f,crc[pos][k])
 assert digests[0]==digests[1],step
print(json.dumps({'steps':n+10,'matched':True,'crc':digests[0]}))
