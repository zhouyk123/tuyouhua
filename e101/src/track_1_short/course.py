"""Course protocol on 4xH200: parameter accounting, the per-step loss report, and the model export.

The course clock starts at the formal start of training (after compile, warmup and the state reset)
and runs through every validation; a run's score is the wall clock of its first validation at or
below 3.28 on the first 10,000,000 targets of fineweb_val_000000.bin (full 50,304-way padded softmax,
no vocabulary mask).
"""
import glob
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

# Upstream's final validation masks tokens the GPT-2 BPE would never emit after the previous token.
# Off for course runs unless explicitly enabled.
CANON_MASK = os.environ.get("CANON_MASK", "0") == "1"
CPLM = os.environ.get("CPLM", "1") == "1"
COURSE_TRAIN_SHARDS = 103


def course_train_shards(pattern: str) -> list[str]:
    """Exactly the 103 FineWeb training shards; validation shards are never retrieval/counting inputs."""
    files = sorted(glob.glob(pattern))
    assert len(files) == COURSE_TRAIN_SHARDS, f"expected {COURSE_TRAIN_SHARDS} course train shards, found {len(files)}"
    bad = [f for f in files if "train" not in Path(f).stem or "val" in Path(f).stem]
    assert not bad, f"retrieval and exact counts accept train shards only: {bad[:3]}"
    return files


def describe() -> str:
    keys = ("WORLD_SIZE", "HINT_STEPS", "AI_BUILD_THREADS", "NGRAM_ROWS", "NGRAM_DIM", "COURSE_NGRAM_STRIPED", "AI_MAX_CORPUS_ORDER",
            "NUM_SCHEDULED_ITERATIONS", "VAL_AT", "STOP_AT_TARGET",
            "TRAIN_SEED", "CANON_MASK", "CPLM", "STAGE_SHIFT", "LR_SCALE", "MLP_HIDDEN_DIM", "TRAIN_FILES", "VAL_FILES")
    return " ".join(f"{k}={os.environ.get(k, '')}" for k in keys)


def parameter_counts(model: torch.nn.Module, ngram_rows: int, ngram_dim: int) -> dict:
    seen, dense = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            dense += p.numel()
    ngram = ngram_rows * ngram_dim
    return {"dense": dense, "ngram": ngram, "total": dense + ngram, "ngram_rows": ngram_rows, "ngram_dim": ngram_dim}


def report(print0, train_losses: torch.Tensor, records: list, total_steps: int, env):
    """Rank-averaged per-step training objective (per token, scheduled auxiliaries included),
    interleaved with the validations in run order. A collective."""
    losses = train_losses.clone()
    dist.all_reduce(losses, op=dist.ReduceOp.AVG)
    losses = losses.tolist()
    if not env.master_process:
        return
    by_step = {step: (loss, wall) for step, loss, wall in records}
    lines = []
    for i, loss in enumerate(losses, 1):
        lines.append(f"step:{i}/{total_steps} train_loss:{loss:.8f}")
        if i in by_step:
            val, wall = by_step[i]
            lines.append(f"validation_step:{i}/{total_steps} val_loss:{val:.8f} wall_clock_seconds:{wall:.6f}")
    print0("[course-training-begin]")
    for line in lines:
        print0(line)
    print0("[course-training-end]")
    out = os.environ.get("OUT_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "training_lines.txt").write_text("\n".join(lines) + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def export(out_dir: str, model, ngram_table, training_manager, env, *, step: int, total_steps: int,
           val_loss: float, wall_clock: float, param_counts: dict):
    """Write the evaluated weights: rank 0 the dense state and eval config, every rank its table shard."""
    d = Path(out_dir) / "model"
    d.mkdir(parents=True, exist_ok=True)
    shard = d / f"ngram-{env.rank:02d}.pt"
    torch.save({"first_row": ngram_table.first_row, "rows": ngram_table.shard.cpu()}, shard)
    if env.master_process:
        state = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save({
            "state_dict": state,
            "ngram_sign_pool": model.ngram_sign_pool.cpu(),
            "forward_args": training_manager.get_forward_args(),
            "yarn": {name: getattr(model, name) for name in ("yarn", "yarn_paired_head", "yarn_wide")},
        }, d / "dense.pt")
    dist.barrier()
    if env.master_process:
        files = {p.name: _sha256(p) for p in sorted(d.glob("*.pt"))}
        config = dict(step=step, total_steps=total_steps, val_loss=val_loss, wall_clock_seconds=wall_clock,
                      world_size=env.world_size, vocab_size=50257, padded_vocab_size=model.vocab_size,
                      model_dim=model.lm_head.in_features, mlp_hidden_dim=model.mlp_hdim,
                      num_layers=model.num_layers, num_heads=model.num_heads,
                      head_dim=model.head_dim, validation_tokens=10_420_224, official_targets=10_000_000,
                      canonical_pair_prior=CANON_MASK,
                      full_shards=int(os.environ.get("AI_FULL_SHARDS", "32")),
                      count_shards=int(os.environ.get("AI_COUNT_SHARDS", "103")),
                      lower_shards=int(os.environ.get("AI_LOW_SHARDS", "12")),
                      build_threads=int(os.environ.get("AI_BUILD_THREADS", "24")),
                      ngram_row_layout="striped-four" if os.environ.get("COURSE_NGRAM_STRIPED") == "1" else "contiguous",
                      corpus_max_order=int(os.environ.get("AI_MAX_CORPUS_ORDER", "8")),
                      parameters=param_counts, env=describe(), files=files)
        (d / "config.json").write_text(json.dumps(config, indent=1, default=str))
    dist.barrier()
