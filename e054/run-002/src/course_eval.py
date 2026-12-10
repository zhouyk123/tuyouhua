"""Course measurements and synthetic compile inputs for the two-rank experiment."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from track_1_short.data import Batch, cu_seqlens_rows
from track_1_short.ngram_table import ngram_row_ids


def synthetic_batches(global_tokens, staging, env):
    rng = torch.Generator().manual_seed(2233 + env.rank)
    while True:
        n = global_tokens // env.world_size
        buf = torch.randint(0, 4096, (n+1,), generator=rng, dtype=torch.int32)
        buf[::512] = 50256
        x, y = buf[:-1], buf[1:].long()
        cu = torch.full((cu_seqlens_rows(n),), n, dtype=torch.int32)
        edges = torch.arange(0,n,512,dtype=torch.int32)
        cu[:len(edges)] = edges
        ids = ngram_row_ids(x)
        batch = Batch(*staging.upload(x,y,cu,ids), ids.numpy(), y, x.numpy())
        params = yield batch
        if params is not None:
            global_tokens = params[0]


@torch.no_grad()
def score(model, table, manager, batches, args, env):
    model.eval()
    total = torch.zeros((),dtype=torch.float64,device=env.device)
    seen = 0
    local_batch = args.val_batch_size // env.world_size
    for start in range(0, args.val_tokens, args.val_batch_size):
        batch = next(batches)
        slots = table.load_eval_batch(batch.ngram_ids)
        losses = model(batch.inputs,batch.targets,batch.cum_seqlens,slots,manager.get_forward_args())
        assert losses.numel() == local_batch
        valid = max(0, min(local_batch, args.val_tokens - start - env.rank * local_batch))
        total += losses.reshape(-1)[:valid].double().sum()
        seen += valid
    dist.all_reduce(total)
    count = torch.tensor(seen, device=env.device)
    dist.all_reduce(count)
    assert count.item() == args.val_tokens == 10_000_000
    model.train()
    return total.item()/args.val_tokens


def save_record(step,tokens,loss,elapsed,model,table,manager,env):
    run = Path.cwd()
    count = sum(p.numel() for p in model.parameters()) + env.world_size * table.shard.numel()
    assert 500_000_000 < count < 2_000_000_000
    info = dict(step=step,train_tokens=tokens,val_loss=loss,seconds=elapsed,parameters=count,
                targets=10_000_000,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    if env.master_process:
        with (run/'validations.jsonl').open('a') as f: print(json.dumps(info),file=f)
    if loss <= 3.28:
        torch.save(table.shard.cpu(),run/f'rows-{env.rank}.pt')
        if env.master_process:
            torch.save(model.state_dict(),run/'model.pt')
            torch.save(model.ngram_sign_pool.cpu(),run/'signs.pt')
    dist.barrier()
