"""Launch or independently replay the two-GPU e053 reference recipe."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    recipe = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory containing the course .bin shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-dir", type=Path, help="create a new directory for training")
    mode.add_argument("--verify", type=Path, help="reload a run with a qualifying checkpoint")
    parser.add_argument("--steps", type=int, help="short run with a full validation at the last step")
    args = parser.parse_args()
    if args.steps is not None and (args.steps < 1 or args.verify):
        parser.error("--steps requires a positive step count in training mode")
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    env["NCCL_DEBUG"] = "WARN"
    env.update(MAIN_STEPS="2520", ACCUM="2", COMPILE="1", E051_FA="3")
    if args.verify:
        run = args.verify.resolve()
        meta = json.loads((run / "manifest.json").read_text())
        env.update(MAIN_STEPS=str(meta["main_steps"]), ACCUM=str(meta["accumulation"]),
                   E051_FA=str(meta["flash_attention"]), COMPILE=str(int(meta["compiled"])))
        default_data = meta["data"]
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run = (args.run_dir or recipe.parent / "runs" / "e053" / stamp).resolve()
        default_data = recipe.parent / "data" / "fineweb10B"
    data = Path(args.data or env.get("DATA_PATH") or env.get("FINEWEB_DIR") or default_data).resolve()
    if not (data / "fineweb_val_000000.bin").is_file():
        parser.error(f"course validation shard missing in {data}")
    if not args.verify and not list(data.glob("fineweb_train_*.bin")):
        parser.error(f"no training shards in {data}")
    env["DATA_PATH"] = str(data)
    if not args.verify:
        run.mkdir(parents=True, exist_ok=False)
        shutil.copytree(recipe / "src", run / "source", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("launch.py", "PROVENANCE.md", "LICENSE"):
            shutil.copy2(recipe / name, run / "source" / name)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
           str(run / "source" / "race.py"), str(run), "--checks", "2400,2460,2500,2520,2560"]
    if args.verify:
        cmd.append("--verify")
    elif args.steps:
        cmd.extend(["--steps", str(args.steps)])
    log_path = run / ("verify.log" if args.verify else "training.txt")
    print(f"Run directory: {run}\nLog: {log_path}", flush=True)
    with log_path.open("a") as out:
        proc = subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
    if proc.returncode:
        print(log_path.read_text()[-3500:], file=sys.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
