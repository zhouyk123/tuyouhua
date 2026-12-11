"""Generate with the e058 neural model and the deterministic training-corpus continuation index."""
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
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--tokens", type=int, default=32)
    opts = parser.parse_args()
    run = opts.run.resolve()
    if (run/"config.json").is_file():
        os.environ["NUM_SCHEDULED_ITERATIONS"] = str(json.loads((run/"config.json").read_text())["main_steps"])
    sys.path.insert(0, str(run/"source"))
    from track_1_short.config import Hyperparameters, TRAINING_STAGES, BLOCK_SIZE, VIRTUAL_SEQ_CAP, LR_COOLDOWN_FRAC, SPLIT_EMBED_STAGE, WS_POST_YARN_EXT
    from track_1_short.schedule import TrainingSchedule
    from track_1_short.distributed import setup_distributed
    from track_1_short.model.gpt import GPT, ForwardScheduleConfig
    from track_1_short.ngram_table import NGRAM_DIM, ngram_row_ids
    from track_1_short.data import cu_seqlens_rows
    from retrieval import ContextIndex,next_probs
    env = setup_distributed()
    config=json.loads((run/"config.json").read_text())
    index=ContextIndex(os.environ.get("DATA_PATH",config["data"]),config["retrieval_shards"],config["retrieval_bits"],env.rank)
    index.start()
    index.wait()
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
    import tiktoken
    tokenizer = tiktoken.get_encoding("gpt2")
    ids = tokenizer.encode(opts.prompt) or [50256]
    model.eval()
    with torch.no_grad():
        for _ in range(opts.tokens):
            context = ids[-2048:]
            inputs = torch.tensor(context + [50256] * (2048-len(context)), device=env.device, dtype=torch.int32)
            row_ids = ngram_row_ids(inputs.cpu()).to(env.device)
            keys, slots = torch.unique(row_ids, sorted=True, return_inverse=True)
            model.ngram_cache[:len(keys)].copy_(full[keys.long()])
            starts = torch.tensor([0,2048],device=env.device,dtype=torch.int32)
            logits = model(inputs,None,starts,slots.int(),cfg)
            last=len(context)-1
            ids.append(int(next_probs(logits[last],index.predict(context),last).argmax()))
    if env.master_process: print(tokenizer.decode(ids))
    index.close()
    dist.destroy_process_group()


if __name__ == "__main__": main()
