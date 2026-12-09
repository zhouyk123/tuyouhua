"""Formal four-H200 run, initialized from seed 42."""
from bench import (torch, dist, os, math, json, argparse, Path, perf_counter, Config,
                   ShallowLM, DistributedDataParallel, DistributedMuon, open_shard, batch, validate)


def training_shape(step, long_micro):
    return (2 * long_micro, 1024) if step <= 1000 else (long_micro, 2048)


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
    parser.add_argument("--steps",type=int,choices=(4400,),default=4400)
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
    val = open_shard(args.data/"fineweb_val_000000.bin")
    n = args.micro * 2048
    dense = False
    for step in range(1,args.steps+1):
        if offset + 4*n + 1 > len(train):
            train = open_shard(next(files))
            offset = 0
        micro, length = training_shape(step, args.micro)
        x,y = batch(train,offset + rank*n,micro,device,length=length)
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
        if should_validate(step, dense):
            value = validate(model,val,rank,device, sequences=24, length=2048)
            elapsed = perf_counter()-start
            if rank == 0:
                print(f"validation_step:{step}/{args.steps} val_loss:{value:.12f} wall_clock_seconds:{elapsed:.6f}", flush=True)
                result = dict(step=step, val_loss=value, validation_tokens=10420224,
                              train_tokens=step*4*n, parameters=params, wall_clock_seconds=elapsed)
                with args.output.with_suffix(".jsonl").open("a") as f:
                    print(json.dumps(result),file=f)
            if value <= 3.28 or step == args.steps:
                if rank == 0:
                    if args.save_model:
                        torch.save(model.state_dict(),args.output.with_suffix(".pt"))
                    args.output.write_text(json.dumps(result,indent=2))
                break
            dense = dense or value <= 3.34
            ddp.train()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
