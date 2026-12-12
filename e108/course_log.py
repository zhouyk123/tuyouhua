"""Create the course-format training.txt for a replayed e108 run."""
import argparse
import json
import math
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def encode(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def write(run, output):
    cfg = read(run/"config.json")
    val = read(run/"validations.jsonl")
    warmup = read(run/"warmup.json")
    verified = read(run/"replay.json")
    if (run/"exit-code.txt").read_text().strip() != "0":
        raise ValueError("native process did not exit successfully")
    loss_values = []
    for line in (run/"training_lines.txt").read_text().splitlines():
        if line.startswith("validation_step:"):
            continue
        match = re.fullmatch(r"step:(\d+)/(\d+) train_loss:([\deE.+-]+)",line)
        if not match or int(match[1]) != len(loss_values)+1 or int(match[2]) != val["step"]:
            raise ValueError(line)
        loss_values.append(float(match[3]))
    model = "512-wide CPLM with normalized document keys and causal prefix voting inspired by sub9, fixed 1.02 evaluation logit scaling with learned copy/sink, four-way striped sharded n-grams and train-only retrieval; nonlinear gate with donor disagreement and second moments, ten active MLP slots, staged copy and candidate schedules inspired by sub10, local adaptation of sub7 with sub6 training kernels and a GPT-2 canonical pair prior with lexical regularization and four shared-negative groups globally with fixed retrieval activation steps"
    data = "Course GPT-2 FineWeb10B training shards; static retrieval and continuation statistics use donor training shards separate from neural batches"
    seconds = val["wall_clock_seconds"]
    if val["targets"] != 10_000_000 or verified["targets"] != val["targets"] or not val["val_loss"] <= 3.28 or not verified["val_loss"] <= 3.28:
        raise ValueError("invalid validation")
    if not math.isfinite(verified["val_loss"]) or abs(verified["val_loss"]-val["val_loss"]) > 2e-5:
        raise ValueError("checkpoint and training disagree")
    if len(loss_values) != val["step"] or not all(math.isfinite(v) for v in loss_values):
        raise ValueError("incomplete loss log")
    raw = next((run/"logs").glob("*.txt")).read_text().splitlines()
    # Use the run-time GPU capture following the version records, after the source dump.
    header = next(i for i,l in enumerate(raw) if l.startswith("Running Triton version "))
    end = raw.index("="*100,header+1)
    gpu = "\n".join(raw[header+1:end]).strip()
    if "NVIDIA-SMI" not in gpu:
        raise ValueError("GPU capture")
    params = dict(recipe=cfg, steps=val["step"], warmup=warmup)
    import torch
    state = torch.load(run/"fit-state.pt",map_location="cpu",weights_only=True)
    params["counted_model_parameters"] = val["parameters"]
    params["fitted_tensors"] = {key:sum(t.numel() for t in item) if isinstance(item,(tuple,list)) else item.numel()
                                for key,item in state.items() if isinstance(item,(tuple,list,torch.Tensor))}
    prep = dict(tokenizer="GPT-2", validation_file="fineweb_val_000000.bin", order="original", next_token_targets=10000000)
    hardware = f"{cfg['world_size']} 卡"
    lines = [f"Title: e108 {hardware} 预训练竞速", "Description:",f"  Model: {model}",f"  Data: {data}",
             f"  Params: From random initialization, {cfg['world_size']} GPUs, {val['step']} scheduled steps.",
             "Dataset: Course FineWeb10B","Preprocess: "+encode(prep),"Architecture: "+model,"Parameters: "+encode(params),
             "","[nvidia-smi]",gpu,"","[Code]"]
    exts = {".py",".cpp",".rs",".toml",".lock",".sh",".json",".sha256",".md"}
    files = sorted(p for p in (run/"source").rglob("*") if p.is_file() and
                   (p.suffix in exts or p.name=="LICENSE") and "__pycache__" not in p.parts)
    helpers = [run/name for name in ("run_h200.sh", "replay.sh", "course_log.py", "compare.py")]
    for f in [run/"config.json", *files, *(p for p in helpers if p.is_file())]:
        lines.append(encode({"path":f.relative_to(run).as_posix(),"contents":f.read_bytes().decode("utf-8")}))
    lines.extend(["","[Training]"])
    lines.extend(f"step:{n}/{val['step']} train_loss:{v}" for n,v in enumerate(loss_values,1))
    lines.extend([f"validation_step:{val['step']}/{val['step']} val_loss:{val['val_loss']} wall_clock_seconds:{seconds}",
                  "", "[Run status]", "Exit Code: 0"])
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n");tmp.replace(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    write(args.run,args.output)
