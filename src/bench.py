"""torchrun four ranks on one H200 node; same corpus prefix for each batch size."""
import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from model import Config, ShallowLM


def open_shard(path):
    h = np.fromfile(path, dtype="<i4", count=256)
    if len(h) != 256 or tuple(h[:2]) != (20240520, 1) or path.stat().st_size != 1024 + 2 * int(h[2]):
        raise ValueError(f"Unexpected FineWeb shard {path}")
    return np.memmap(path, mode="r", dtype="<u2", offset=1024)


def batch(dataset, offset, sequences, device, length=2048):
    n = length * sequences
    z = torch.from_numpy(dataset[offset:offset+n+1].astype(np.int64)).to(device)
    return z[:-1].view(sequences,length), z[1:].view(sequences,length)


class DistributedMuon:
    """Each rank owns 3 of 12 matrices per shape and exchanges BF16 updates."""
    def __init__(self, model, rank, world):
        groups = defaultdict(list)
        for block in model.blocks:
            for p in block.parameters():
                if p.ndim == 2:
                    groups[tuple(p.shape)].append(p)
        self.groups = []
        for weights in groups.values():
            assert len(weights) % world == 0
            owned = weights[rank::world]
            self.groups.append((weights, owned, torch.zeros_like(torch.stack(owned).detach())))
        self.world = world

    @torch.no_grad()
    def step(self, lr):
        for weights, owned, buf in self.groups:
            grad = torch.stack([p.grad for p in owned])
            buf.lerp_(grad, 0.05)
            x = grad.lerp(buf, 0.95).bfloat16()
            transpose = x.size(-2) > x.size(-1)
            if transpose:
                x = x.transpose(-2,-1)
            x = x / (torch.linalg.vector_norm(x, dim=(-2,-1), keepdim=True) + 1e-7)
            for _ in range(5):
                gram = x @ x.transpose(-2,-1)
                x = 3.4445*x + (-4.775*gram + 2.0315*(gram@gram)) @ x
            update = (x.transpose(-2,-1) if transpose else x).contiguous()
            all_updates = torch.empty((len(weights), *weights[0].shape), device=x.device, dtype=x.dtype)
            dist.all_gather_into_tensor(all_updates, update)
            scale = math.sqrt(max(1, weights[0].size(0)/weights[0].size(1)))
            for i,p in enumerate(weights):
                j = (i % self.world)*len(owned) + i//self.world
                p.mul_(1-lr*0.1).add_(all_updates[j], alpha=-lr*scale)


@torch.inference_mode()
def validate(model, val, rank, device, *, total=10420224, sequences=24, length=2048):
    per_rank = sequences * length
    stride = dist.get_world_size() * per_rank
    assert total % stride == 0 and len(val) >= total+1
    sums = torch.zeros(2,device=device,dtype=torch.float64)
    model.eval()
    for i in range(0,total,stride):
        x,y = batch(val,i+rank*per_rank,sequences,device,length)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            loss = model(x,y)
        sums[0] += loss.double()*y.numel()
        sums[1] += y.numel()
    dist.all_reduce(sums)
    nll,count = sums.tolist()
    assert count == total and math.isfinite(nll)
    return nll/count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro",type=int,choices=(16,24),required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=120)
    parser.add_argument("--save-model",action="store_true")
    args = parser.parse_args()
    if args.steps < 120:
        parser.error("--steps must be at least 120")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda",rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == 4
    torch.manual_seed(42)
    model = ShallowLM(Config()).to(device)
    params = sum(p.numel() for p in model.parameters())
    assert 500_000_000 < params < 2_000_000_000
    for block in model.blocks:
        block.compile()
    ddp = DistributedDataParallel(model,device_ids=[rank],static_graph=True,
                                  broadcast_buffers=False,gradient_as_bucket_view=True)
    muon = DistributedMuon(model,rank,4)
    matrix = {id(p) for weights,_,_ in muon.groups for p in weights}
    tables = [e.weight for m in model.memory.values() for e in m.tables]
    excluded = matrix | {id(p) for p in tables}
    rest = [p for p in model.parameters() if id(p) not in excluded]
    adam = torch.optim.AdamW([{"params":tables},{"params":rest}],betas=(0.9,0.95),weight_decay=0.1,fused=True)
    files = iter(sorted(args.data.glob("fineweb_train_*.bin")))
    train = open_shard(next(files))
    offset = 0
    val = open_shard(args.data/"fineweb_val_000000.bin")
    n = args.micro * 2048
    torch.cuda.synchronize()
    start = perf_counter()
    samples = []
    for step in range(1,args.steps+1):
        if step == 21:
            dist.barrier()
            torch.cuda.synchronize()
            warm_seconds = perf_counter()-start
            torch.cuda.reset_peak_memory_stats()
            timed = perf_counter()
        events = None
        if step in (40, 60, 80, 100, 120):
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
        if offset + 4*n + 1 > len(train):
            train = open_shard(next(files))
            offset = 0
        x,y = batch(train,offset + rank*n,args.micro,device)
        offset += 4*n
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = ddp(x,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        warm = min(step/50,1)
        if events:
            events[1].record()
        muon.step(0.02*warm)
        if events:
            events[2].record()
        for pg,lr in zip(adam.param_groups,(0.01,0.0004)):
            pg["lr"] = lr*warm
        adam.step()
        if events:
            events[3].record()
            samples.append(events)
        ddp.zero_grad(set_to_none=True)
        v = loss.detach()
        dist.all_reduce(v)
        if rank == 0:
            print(f"step:{step}/{args.steps} train_loss:{v.item()/4:.8f}",flush=True)
    dist.barrier()
    torch.cuda.synchronize()
    duration = perf_counter()-timed
    peak = torch.tensor(torch.cuda.max_memory_allocated(),device=device)
    dist.all_reduce(peak,op=dist.ReduceOp.MAX)
    component_ms = torch.tensor([
        sum(e[j].elapsed_time(e[j+1]) for e in samples)/len(samples)
        for j in range(3)
    ],device=device)
    dist.all_reduce(component_ms,op=dist.ReduceOp.MAX)
    val_start = perf_counter()
    value = validate(model,val,rank,device)
    if rank == 0:
        elapsed = perf_counter() - start
        print(f"validation_step:{args.steps}/{args.steps} val_loss:{value:.12f} wall_clock_seconds:{elapsed:.6f}",flush=True)
        measured_steps = args.steps - 20
        result = dict(steps=args.steps, train_tokens=args.steps*4*n, wall_clock_seconds=elapsed, micro=args.micro, accumulation=1, parameters=params, tokens_per_step=4*n,
                      warmup_seconds=warm_seconds, seconds_per_step=duration/measured_steps,
                      tokens_per_second=4*n*measured_steps/duration, peak_gib=peak.item()/2**30,
                      sampled_ms=dict(zip(("input_forward_backward_clip","muon","adamw"),component_ms.tolist())),
                      validation_tokens=10420224,val_loss=value,validation_seconds=perf_counter()-val_start)
        print(json.dumps(result),flush=True)
        args.output.write_text(json.dumps(result,indent=2))
        if args.save_model:
            torch.save(model.state_dict(),args.output.with_suffix(".pt"))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
