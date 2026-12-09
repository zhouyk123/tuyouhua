"""Formal four-H200 run, initialized from seed 42."""
from bench import (torch, dist, os, math, json, argparse, Path, perf_counter, Config,
                   ShallowLM, DistributedDataParallel, DistributedMuon, open_shard, batch, validate)


def scale(step):
    return min(step / 50, 1.) * (1. - .95 * max(step - 2000, 0) / 2400)


def should_validate(step, dense):
    return (step in (1000, 2000, 2800, 3400)
            or (step >= 3800 and step % 200 == 0)
            or (dense and step % 100 == 0))

def adam_groups(model, matrix):
    tables = [e.weight for m in model.memory.values() for e in m.tables]
    excluded = {id(model.head.weight)} | matrix | {id(p) for p in tables}
    rest = [p for p in model.parameters() if id(p) not in excluded]
    return [{"params":tables, "peak_lr":0.01}, {"params":rest, "peak_lr":0.0004},
            {"params":[model.head.weight], "peak_lr":0.001}]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro",type=int,choices=(24,),required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,choices=(120,),default=120)
    parser.add_argument("--checkpoint-head",choices=("on","off"),required=True)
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
    model.checkpoint_head = args.checkpoint_head == "on"
    params = sum(p.numel() for p in model.parameters())
    assert 500_000_000 < params < 2_000_000_000
    dist.barrier()
    torch.cuda.synchronize()
    start = perf_counter()
    for block in model.blocks:
        block.compile()
    ddp = DistributedDataParallel(model,device_ids=[rank],static_graph=True,
                                  broadcast_buffers=False,gradient_as_bucket_view=True)
    muon = DistributedMuon(model,rank,4)
    matrix = {id(p) for weights,_,_ in muon.groups for p in weights}
    adam = torch.optim.AdamW(adam_groups(model,matrix),betas=(0.9,0.95),weight_decay=0.1,fused=True)
    files = iter(sorted(args.data.glob("fineweb_train_*.bin")))
    train = open_shard(next(files))
    offset = 0

    n = args.micro * 2048
    dense = False
    for step in range(1,args.steps+1):
        if step == 21:
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            timed = perf_counter()
        if offset + 4*n + 1 > len(train):
            train = open_shard(next(files))
            offset = 0
        x,y = batch(train,offset + rank*n,args.micro,device)
        offset += 4*n
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = ddp(x,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        warm = scale(step)

        muon.step(0.02*warm)
        for pg in adam.param_groups:
            pg["lr"] = pg["peak_lr"]*warm
        adam.step()
        ddp.zero_grad(set_to_none=True)
        v = loss.detach()
        dist.all_reduce(v)
        if rank == 0:
            print(f"step:{step}/{args.steps} train_loss:{v.item()/4:.8f}", flush=True)
    torch.cuda.synchronize()
    totals = torch.tensor([perf_counter()-timed, torch.cuda.max_memory_allocated()/2**30,
                           torch.cuda.max_memory_reserved()/2**30], device=device,dtype=torch.float64)
    dist.all_reduce(totals,op=dist.ReduceOp.MAX)
    if rank == 0:
        elapsed,allocated,reserved=totals.tolist()
        result=dict(checkpoint_head=args.checkpoint_head, measured_steps=100, warmup_steps=20,
                    seconds_per_step=elapsed/100, tokens_per_second=100*4*n/elapsed,
                    max_allocated_gib_per_gpu=allocated,max_reserved_gib_per_gpu=reserved)
        args.output.write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
