"""Reload e054 weights in two fresh processes and replay the fixed validation prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    opts = parser.parse_args()
    run = opts.run.resolve()
    if (run/"config.json").is_file():
        recipe = json.loads((run/"config.json").read_text())
        os.environ["NUM_SCHEDULED_ITERATIONS"] = str(recipe["main_steps"])
        os.environ["E055_EARLY_MTP"] = "1" if recipe.get("early_mtp") else "0"
    sys.path.insert(0, str(run/"source"))
    from track_1_short.config import Hyperparameters, TRAINING_STAGES, BLOCK_SIZE, VIRTUAL_SEQ_CAP, LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, WS_POST_YARN_EXT
    from track_1_short.schedule import TrainingSchedule
    from track_1_short.distributed import setup_distributed
    from track_1_short.model.gpt import GPT, ForwardScheduleConfig
    from track_1_short.ngram_table import NGRAM_DIM, ngram_row_ids
    from track_1_short.data import cu_seqlens_rows
    env = setup_distributed()
    args = Hyperparameters()
    result = json.loads((run/"validations.jsonl").read_text().splitlines()[-1])
    assert result["val_loss"] <= 3.28
    schedule = TrainingSchedule(TRAINING_STAGES,args.num_scheduled_iterations,args.num_extension_iterations,
                                device=env.device,cooldown_frac=LR_COOLDOWN_FRAC,split_embed_stage=SPLIT_EMBED_STAGE,
                                ws_post_yarn_ext=WS_POST_YARN_EXT)
    step = result["step"]
    n = args.val_batch_size//env.world_size
    max_train = max(s.batch_size for s in TRAINING_STAGES)//env.world_size
    model = GPT(50257,11,6,128,768,max(n,4*max_train),ngram_dim=NGRAM_DIM,world_size=env.world_size,device=env.device).to(env.device)
    model.cast_matrix_weights_bf16()
    model.load_state_dict(torch.load(run/"model.pt",map_location="cpu",weights_only=True))
    shard = torch.load(run/f"rows-{env.rank}.pt",map_location=env.device,weights_only=True)
    full = shard.new_empty(shard.shape[0]*env.world_size,shard.shape[1])
    dist.all_gather_into_tensor(full,shard.contiguous())
    del shard
    short,long = TRAINING_STAGES[0].window_sizes
    for start,_ in schedule.boundaries[1:]:
        if start > step: break
        (s,l) = schedule.lookup(start)[0].window_sizes
        if l != long:
            model.yarn_wide.apply(long*BLOCK_SIZE,l*BLOCK_SIZE)
            for yarn in (model.yarn,model.yarn_paired_head):
                yarn.apply(short*BLOCK_SIZE,s*BLOCK_SIZE)
        short,long = s,l
    if step == schedule.total_steps: long = WS_POST_YARN_EXT
    stage = schedule.lookup(step)[0]
    cfg = ForwardScheduleConfig(mtp_weights=schedule.mtp_weights[step],prefix_weight=schedule.prefix_weights[step],
                                ws_short=short*BLOCK_SIZE,ws_long=long*BLOCK_SIZE,
                                train_max_seq_len=min(stage.train_max_seq_len,VIRTUAL_SEQ_CAP))
    path = opts.data/"fineweb_val_000000.bin"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()=="5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640"
    tokens = np.memmap(path,mode="r",offset=1024,dtype="<u2")
    from retrieval import ContextIndex
    index=ContextIndex(opts.data,recipe["retrieval_shards"],recipe["retrieval_bits"],env.rank)
    index.start()
    index.wait()
    assert index.manifest["shards"] == json.loads((run/"retrieval.json").read_text())["shards"]
    model.eval()
    model = torch.compile(model,fullgraph=True,dynamic=False)
    total = torch.zeros((), dtype=torch.float64,device=env.device)
    count = 0
    with torch.no_grad():
        for start in range(0,args.val_tokens,args.val_batch_size):
            offset = start + env.rank*n
            seq = torch.from_numpy(tokens[offset:offset+n+1].astype(np.int32))
            ids = ngram_row_ids(seq[:-1]).to(env.device)
            unique,slots = torch.unique(ids,sorted=True,return_inverse=True)
            model.ngram_cache[:len(unique)].copy_(full[unique.long()])
            starts = torch.cat((torch.where(seq[:-1]==50256)[0],torch.arange(0,n,2048))).unique(sorted=True)
            cu = torch.full((cu_seqlens_rows(n),),n,dtype=torch.int32,device=env.device)
            cu[0] = 0
            cu[1:len(starts)+1] = starts.to(env.device)
            loss = model(seq[:-1].to(env.device),seq[1:].long().to(env.device),cu,slots.int(),cfg)
            valid = max(0, min(n, args.val_tokens - offset))
            # Use ordinary probability-space arithmetic in float64 as an independent check.
            sparse,_=index.target_mass(seq[:-1].numpy(),seq[1:].numpy())
            w,pr=torch.from_numpy(sparse).to(env.device,torch.float64)
            probabilities=(1-w)*torch.exp(-loss.double().flatten())+w*pr
            total -= probabilities[:valid].log().sum()
            count += valid
    dist.all_reduce(total)
    count = torch.tensor(count, device=env.device)
    dist.all_reduce(count)
    assert count.item() == args.val_tokens == result["targets"] == 10_000_000
    replay = total.item()/args.val_tokens
    assert abs(replay-result["val_loss"]) < 1e-5, (replay,result)
    if env.master_process:
        data = dict(step=step,val_loss=replay,targets=args.val_tokens,delta=replay-result["val_loss"])
        (run/"verification.json").write_text(json.dumps(data,indent=2))
        print(data,flush=True)
    index.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
