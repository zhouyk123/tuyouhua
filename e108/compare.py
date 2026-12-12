"""Compare a finished run with the two-card reference for the same schedule."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def summarize(run):
    if (run/"exit-code.txt").read_text().strip() != "0":
        raise ValueError("run did not exit cleanly")
    config = read(run/"config.json")
    val = read(run/"validations.jsonl")
    if val["targets"] != 10_000_000:
        raise ValueError("wrong validation size")
    streams = {}
    for rank in range(config["world_size"]):
        part = read(run/f"streams-{rank}.json")
        if part.keys() & streams.keys():
            raise ValueError("duplicated stream")
        streams.update(part)
    if sorted(streams) != list("0123"):
        raise ValueError("missing stream")
    losses = [float(line.split("train_loss:")[1]) for line in (run/"training_lines.txt").read_text().splitlines() if line.startswith("step:")]
    if len(losses) != val["step"]:
        raise ValueError("incomplete step log")
    return config, val, streams, losses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    cfg, val, streams, losses = summarize(args.run)
    ref = args.reference or Path(__file__).resolve().parent/"reference"/str(val["step"])
    base, old, original, previous = summarize(ref)
    exclude = {"world_size", "AI_BUILD_THREADS", "TRAIN_FILES", "VAL_FILES"}
    diff = {k:(base.get(k),cfg.get(k)) for k in sorted(set(base)|set(cfg)) if k not in exclude and base.get(k)!=cfg.get(k)}
    changed = {i:[k for k,v in original[i].items() if streams[i].get(k)!=v] for i in original}
    changed = {k:v for k,v in changed.items() if v}
    activations = {k:v["first_step"] for k,v in val["timeline"]["training_hints"].items()}
    expected = {k:v["first_step"] for k,v in old["timeline"]["training_hints"].items()}
    if activations != expected:
        diff["observed_activations"] = (expected, activations)
    source = args.run/"source"
    if source.is_dir():
        for line in (Path(__file__).resolve().parent/"metadata"/"source.sha256").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            file = source/name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
                diff[name] = "missing or modified file"
    print("recipe differences:", diff, "stream CRC differences:", changed)
    print("threads:",cfg["AI_BUILD_THREADS"],"activation:",val["timeline"]["training_hints"])
    print("val_loss:",val["val_loss"],"delta:",val["val_loss"]-old["val_loss"],"seconds:",val["wall_clock_seconds"])
    if diff or changed or len(previous)!=len(losses):
        raise SystemExit("Review mismatches before comparing speed or attributing differences to GPUs.")
    print("train_loss MAE:",mean(abs(a-b) for a,b in zip(losses,previous,strict=True)))


if __name__=="__main__":
    main()
