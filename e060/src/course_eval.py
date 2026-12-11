"""Course measurements and synthetic compile inputs for the two-rank experiment."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from retrieval import mixed_loss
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
def score(model, table, manager, batches, args, env, index):
    model.eval()
    index.wait()
    total = torch.zeros(5,dtype=torch.float64,device=env.device)
    seen = 0
    local_batch = args.val_batch_size // env.world_size
    for start in range(0, args.val_tokens, args.val_batch_size):
        batch = next(batches)
        lookup = index.queries.submit(index.target_mass,batch.inputs_cpu,batch.targets_cpu.numpy())
        slots = table.load_eval_batch(batch.ngram_ids)
        losses = model(batch.inputs,batch.targets,batch.cum_seqlens,slots,manager.get_forward_args())
        assert losses.numel() == local_batch
        valid = max(0, min(local_batch, args.val_tokens - start - env.rank * local_batch))
        weights,lengths=lookup.result()
        prediction=torch.from_numpy(weights).to(env.device)
        base=losses.reshape(-1)[:valid].double()
        combined=mixed_loss(losses,prediction)[:valid].double()
        hit=prediction[0,:valid]>0
        total[0]+=combined.sum()
        total[1]+=base.sum()
        total[2]+=hit.sum()
        total[3]+=(base*hit).sum()
        total[4]+=(combined*hit).sum()
        seen += valid
    dist.all_reduce(total)
    count = torch.tensor(seen, device=env.device)
    dist.all_reduce(count)
    assert count.item() == args.val_tokens == 10_000_000
    model.train()
    fused,base,hits,base_hits,fused_hits=total.tolist()
    return fused/args.val_tokens,dict(neural_only_loss=base/args.val_tokens,hit_rate=hits/args.val_tokens,
                                      matched_base_nll=base_hits/max(hits,1),matched_mixed_nll=fused_hits/max(hits,1))


def save_record(step,tokens,loss,elapsed,model,table,manager,env,diagnostics,manifest):
    run = Path.cwd()
    count = sum(p.numel() for p in model.parameters()) + env.world_size * table.shard.numel()
    assert 500_000_000 < count < 2_000_000_000
    info = dict(step=step,train_tokens=tokens,val_loss=loss,seconds=elapsed,parameters=count,
                targets=10_000_000,**diagnostics,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    if env.master_process:
        (run/"retrieval.json").write_text(json.dumps(manifest,indent=2)+"\n")
        with (run/'validations.jsonl').open('a') as f: print(json.dumps(info),file=f)
    if loss <= 3.28 or os.environ.get("SAVE_DIAGNOSTIC", "0") == "1":
        torch.save(table.shard.cpu(),run/f'rows-{env.rank}.pt')
        if env.master_process:
            torch.save(model.state_dict(),run/'model.pt')
            torch.save(model.ngram_sign_pool.cpu(),run/'signs.pt')
    dist.barrier()
