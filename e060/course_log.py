"""Package the recorded e060 artifacts as a course submission, preserving source bytes as UTF-8."""
import argparse
import json
import math
from pathlib import Path


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def gpu_capture(run):
    logs = list((run / "logs").glob("*.txt"))
    if len(logs) != 1:
        raise ValueError("Expected one rank-0 environment log")
    lines = logs[0].read_text().splitlines()
    # Search after the environment header. The same log starts with the full training source.
    header = next(i for i, line in enumerate(lines) if line.startswith("Running Triton version "))
    end = lines.index("=" * 100, header + 1)
    capture = "\n".join(lines[header + 1:end]).strip()
    if "| NVIDIA-SMI " not in capture:
        raise ValueError("Missing recorded nvidia-smi output")
    return capture


def package(run, output, exit_code):
    if exit_code:
        raise ValueError("A deliverable requires a successful training process")
    def read(name):
        return json.loads((run / name).read_text())

    def rows(name):
        return [json.loads(line) for line in (run / name).read_text().splitlines()]

    cfg = read("config.json")
    losses = rows("train_losses.jsonl")
    checks = rows("validations.jsonl")
    total = cfg["main_steps"] + 72
    if [r["step"] for r in losses] != list(range(1, total + 1)) or not all(
        math.isfinite(r["train_loss"]) for r in losses
    ):
        raise ValueError("Incomplete or non-finite training loss history")
    if len(checks) != 1 or checks[0]["step"] != total:
        raise ValueError("Expected one final validation at the end of the e060 schedule")
    v = checks[0]
    if v["targets"] != 10_000_000 or not math.isfinite(v["val_loss"]) or not 0 < v["seconds"] < math.inf:
        raise ValueError("Invalid final validation record")

    source = run / "source"
    params = dict(steps=total, main_steps=cfg["main_steps"], seed=cfg["seed"], world_size=cfg["gpus"],
                  parameters=v["parameters"], train_tokens=v["train_tokens"],
                  global_batch_tokens=[65536,131072,196608,163840,65536],
                  retrieval_shards=cfg["retrieval_shards"], retrieval_bits=cfg["retrieval_bits"],
                  warmup=read("warmup.json"), concurrent_index_build_seconds=read("retrieval.json")["build_seconds"])
    prep = dict(tokenizer="GPT-2", vocabulary_size=50257, validation_file="fineweb_val_000000.bin",
                validation_targets=v["targets"], order="original contiguous prefix",
                validation_sha256="5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640")
    lines = [
        "Title: e060 双 L20Z 短调度预训练与长后缀检索",
        "Description:",
        "  Model: 随机初始化的 ANVIL2 Transformer，FP8 训练，分片 n-gram 表与因果检索概率混合。",
        "  Data: 课程 FineWeb10B GPT-2 训练分片。正式开训后从 103 个训练分片并行建索引。",
        f"  Params: 种子 {cfg['seed']}，主调度 {cfg['main_steps']} 步，含扩展共 {total} 步，正式时间覆盖开训至最终验证结束。",
        "Dataset: FineWeb sample-10BT",
        "Preprocess: " + encode(prep),
        "Architecture: 11-layer Transformer, hidden size 768, 6 heads, sharded n-gram embeddings and exact suffix retrieval",
        "Parameters: " + encode(params),
        "", "[nvidia-smi]", gpu_capture(run), "", "[Code]",
    ]
    files = sorted(f for f in source.rglob("*") if f.is_file() and "__pycache__" not in f.parts
                   and (f.suffix in {".py", ".cpp", ".sha256", ".md"} or f.name == "LICENSE"))
    wrappers = [run / name for name in ("launch.py", "course_log.py") if (run / name).is_file()]
    for path in [run / "config.json", *wrappers, *files]:
        lines.append(encode(dict(path=path.relative_to(run).as_posix(), contents=path.read_bytes().decode("utf-8"))))
    lines.extend(["", "[Training]"])
    for row in losses:
        lines.append(f"step:{row['step']}/{total} train_loss:{row['train_loss']}")
    lines.append(f"validation_step:{total}/{total} val_loss:{v['val_loss']} wall_clock_seconds:{v['seconds']}")
    lines.extend(["", "[Run status]", "Exit Code: 0"])
    tmp = output.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # A historical run already has a final record and a successful distributed shutdown.
    native = args.run / "console.txt"
    log = (native if native.exists() else args.run / "training.txt").read_text()
    if "peak memory allocated:" not in log or "ChildFailedError" in log:
        raise SystemExit("Missing successful native training terminator")
    package(args.run, args.output, 0)
