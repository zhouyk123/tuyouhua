"""A count-based continuation model over immutable training shards, combined with a neural LM."""
import ctypes as ct
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
KEEP = 12
PTR = ct.c_void_p
THREADS = 8


@lru_cache(maxsize=1)
def library():
    # Compile only the native operations before formal timing. No corpus reads occur here.
    tmp = tempfile.TemporaryDirectory(prefix="e058-code-")
    binary = Path(tmp.name)/"context.so"
    subprocess.run(["g++","-O3","-march=native","-std=c++17","-fopenmp","-shared","-fPIC",
                    str(HERE/"context_index.cpp"),"-o",str(binary)],check=True)
    lib = ct.CDLL(str(binary))
    lib.build.argtypes = [PTR,ct.c_uint32,PTR,ct.c_uint]
    lib.pack.argtypes=[PTR,ct.POINTER(PTR),ct.c_int,ct.c_uint]
    lib.pack.restype=None
    lib.query.argtypes = [PTR,ct.c_int,ct.c_int,ct.POINTER(PTR),ct.POINTER(PTR),
                          PTR,ct.c_int,ct.c_uint,ct.c_int,PTR,PTR,PTR,PTR,ct.c_int]
    lib.build.restype = lib.query.restype = None
    lib.tempdir = tmp
    return lib


def corpus(path):
    header = np.fromfile(path,dtype="<i4",count=256)
    n = int(header[2])
    if tuple(header[:2]) != (20240520,1) or path.stat().st_size != 1024+2*n or not 0<n<2**31:
        raise ValueError(f"unexpected shard header/size {path}")
    return np.memmap(path,mode="r",dtype="<u2",offset=1024,shape=(n,))


class ContextIndex:
    def __init__(self, data, shards, bits, rank, threads=THREADS):
        assert 1<=shards<=103 and 12<=bits<=25
        self.lib = library()
        self.data,self.shards,self.bits,self.rank = Path(data),shards,bits,rank
        self.threads = threads
        self.shape = (8*(1<<bits),)
        self.queries = ThreadPoolExecutor(max_workers=1)
        self.built_at = None
        self.tables = []
        self.tokens = []
        self.ready = False

    def start(self):
        self.t0 = time.perf_counter()
        self.files=[self.data/f"fineweb_train_{i:06d}.bin" for i in range(1,self.shards+1)]
        if self.rank == 0:
            self.temp=tempfile.TemporaryDirectory(prefix="sii-e058-",dir="/dev/shm")
            self.expected = {name:digest for digest,name in (line.split() for line in (HERE/"course.sha256").read_text().splitlines())}
            self.pool=ThreadPoolExecutor(max_workers=min(12,self.shards))
            self.jobs=[self.pool.submit(self._group,g,self.files[g*8:g*8+8]) for g in range((self.shards+7)//8)]
            self.collector=ThreadPoolExecutor(max_workers=1)
            self.finished=self.collector.submit(self._collect)

    def _build(self,path):
        seq=corpus(path)
        with path.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest!=self.expected[path.name]: raise ValueError(f"training shard hash mismatch: {path.name}")
        table=np.zeros(1<<self.bits,dtype=np.uint64)
        self.lib.build(seq.ctypes.data,len(seq),table.ctypes.data,self.bits)
        return table,dict(name=path.name,sha256=digest,tokens=len(seq))

    def _group(self,g,files):
        parts,info=zip(*(self._build(path) for path in files))
        table=np.memmap(Path(self.temp.name)/str(g),mode="w+",shape=self.shape,dtype=np.uint64)
        inputs=(PTR*len(parts))(*(a.ctypes.data for a in parts))
        self.lib.pack(table.ctypes.data,inputs,len(parts),self.bits)
        return info

    def _collect(self):
        info=[item for job in self.jobs for item in job.result()]
        return info,time.perf_counter()-self.t0

    def wait(self):
        if self.ready: return
        result=[None]
        if self.rank==0:
            try:
                info,seconds=self.finished.result()
                result[0]=(self.temp.name,info,seconds,None)
            except Exception as exc: result[0]=(None,None,None,repr(exc))
        dist.broadcast_object_list(result,src=0)
        path,info,seconds,error=result[0]
        if error: raise RuntimeError(error)
        self.manifest=dict(shards=info,bits=self.bits,build_seconds=seconds,
                           source="training-only exact suffix 5 to 64 tokens, causal cursor extension",
                           mixture_version=2)
        self.tokens=[corpus(p) for p in self.files]
        self.tables=[np.memmap(Path(path)/str(i),mode="r",shape=self.shape,dtype=np.uint64) for i in range((self.shards+7)//8)]
        self.cp=(PTR*self.shards)(*[a.ctypes.data for a in self.tokens])
        self.sizes=np.array([len(x) for x in self.tokens],dtype=np.uint32)
        self.tp=(PTR*len(self.tables))(*[a.ctypes.data for a in self.tables])
        self.ready=True

    def predict(self,x):
        x=np.ascontiguousarray(x,dtype=np.uint16)
        ids=np.zeros((len(x),KEEP),np.uint16)
        counts=np.zeros_like(ids)
        gate=np.zeros(len(x),np.float32)
        lengths=np.zeros(len(x),np.uint8)
        self.lib.query(x.ctypes.data,len(x),2048,self.cp,self.tp,self.sizes.ctypes.data,self.shards,self.bits,self.threads,
                       ids.ctypes.data,counts.ctypes.data,gate.ctypes.data,lengths.ctypes.data,KEEP)
        return ids,counts,gate,lengths

    def target_mass(self,x,y):
        ids,counts,gate,lengths=self.predict(x)
        mass=np.sum((ids==np.asarray(y)[:,None])*counts,axis=1,dtype=np.int32)
        denom=counts.sum(axis=1,dtype=np.int32).clip(min=1)
        return np.stack([gate,(mass/denom).astype(np.float32)]),lengths

    def close(self):
        self.queries.shutdown()
        self.tables.clear()
        self.tokens.clear()
        if self.rank==0:
            self.pool.shutdown()
            self.collector.shutdown()
            self.temp.cleanup()


def mixed_loss(neural_nll,lookup):
    # Each row is a convex mixture of the normalized 50,257-way LM and a normalized sparse LM.
    gate,prob=lookup
    base=neural_nll.flatten().float()
    return -torch.logaddexp(torch.log1p(-gate)-base,(gate*prob).log())


def next_probs(logits, prediction, t):
    ids,counts,gate,_=prediction
    p=logits.float().softmax(-1)*(1-float(gate[t]))
    if gate[t]>0:
        tokens=torch.as_tensor(ids[t].astype(np.int64),device=p.device)
        weights=torch.as_tensor(counts[t].astype(np.float32),device=p.device)
        p.index_add_(0,tokens,weights*(float(gate[t])/weights.sum()))
    return p
