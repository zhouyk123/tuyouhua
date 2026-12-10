import json
import math
import os
import shlex


def finish(run, status, command):
    limit = int(os.environ.get("STEP_LIMIT", "3972"))
    def read(name):
        path = run / name
        return [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []
    losses = read("train_losses.jsonl")
    checks = read("validations.jsonl")
    iters = len(losses)
    if not status:
        assert [r["step"] for r in losses] == list(range(1,iters+1))
        assert all(math.isfinite(r["train_loss"]) for r in losses)
        assert checks and checks[-1]["step"] == iters and all(r["targets"] == 10_000_000 and math.isfinite(r["val_loss"]) for r in checks)
        assert (iters == limit or checks[-1]["val_loss"] <= 3.28)
    events = {r["step"]:r for r in checks}
    with (run/"training.tmp").open("w") as f:
        def line(*args): print(*args,file=f)
        line("Title: e054 ANVIL four-H200 pretraining" + (" smoke" if limit == 2 else ""))
        line("Description:\n  Model: e054 mixed-width attention with owner-sharded n-gram memory.\n  Data: Course GPT-2 FineWeb train shards.\n  Params: Seed 42, one microbatch per rank, formal clock starts before first training data fetch and includes all validations.")
        warmup = run / "warmup.json"
        if warmup.exists() or status == 0:
            line("  Warmup:", json.dumps(json.loads(warmup.read_text())))
        line("Dataset: FineWeb sample-10BT")
        line("Preprocess:",json.dumps(dict(tokenizer="gpt2",validation_target_tokens=10_000_000, shard="fineweb_val_000000.bin", order="original prefix",document_start="eos")))
        line("Architecture: e054 11-layer transformer, model width 768, ANVIL and sparse Adam")
        line("Parameters:",json.dumps(dict(steps=iters,planned_max_steps=limit,world_size=4,seed=42,main_steps=3900)))
        line("Command:", shlex.join(command))
        line("[nvidia-smi]")
        line((run/"nvidia-smi.txt").read_text().rstrip())
        line("[Code]")
        for p in [run/"infer.py",run/"config.json",*sorted((run/"source").rglob("*.py")),run/"source"/"start.sh",run/"source"/"PROVENANCE.md",run/"source"/"LICENSE"]:
            line(json.dumps(dict(path=str(p.relative_to(run)),contents=p.read_text())))
        line("[Training]")
        for r in losses:
            step=r["step"]
            line(f'step:{step}/{iters} train_loss:{r["train_loss"]:.9f}')
            if step in events:
                v=events[step]
                line(f'validation_step:{step}/{iters} val_loss:{v["val_loss"]:.12f} wall_clock_seconds:{v["seconds"]:.6f}')
        line("\n[Run status]")
        line(f"Exit Code: {status}")
    (run/"training.tmp").replace(run/"training.txt")
