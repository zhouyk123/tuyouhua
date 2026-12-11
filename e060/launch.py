"""Launch the verified e060 training schedule or replay a saved checkpoint on two GPUs."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

from course_log import package


def main():
    recipe = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory containing the FineWeb GPT-2 shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-dir", type=Path, help="new training directory (default: runs/e060/<timestamp>)")
    mode.add_argument("--verify", type=Path, help="replay a run that has a qualifying checkpoint")
    args = parser.parse_args()
    env = os.environ.copy()
    if args.verify:
        run = args.verify.resolve()
        config = json.loads((run / "config.json").read_text())
        default_data = config["data"]
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run = (args.run_dir or recipe.parent / "runs" / "e060" / stamp).resolve()
        default_data = recipe.parent / "data" / "fineweb10B"
    data = Path(args.data or env.get("DATA_PATH") or env.get("FINEWEB_DIR") or default_data).resolve()
    if not (data / "fineweb_val_000000.bin").is_file():
        parser.error(f"missing course validation shard in {data}")
    if not args.verify and not any(data.glob("fineweb_train_*.bin")):
        parser.error(f"missing course training shards in {data}")

    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    env.update(DATA_PATH=str(data), PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1", NCCL_DEBUG="WARN")
    compat = Path.home() / ".cache/tuyouhua/compat13/unpacked/usr/local/cuda-13.0/compat"
    runtime = Path(sysconfig.get_path("purelib")) / "nvidia/cu13/lib"
    paths = [str(path) for path in (compat, runtime) if path.is_dir()]
    if env.get("LD_LIBRARY_PATH"):
        paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)

    if args.verify:
        script = [str(recipe / "src" / "verify.py"), str(run), "--data", str(data)]
        log_name = "verify.log"
    else:
        main_steps, checks, seed = 1536, "", 42
        env.update(NUM_SCHEDULED_ITERATIONS=str(main_steps), CHECKS=checks, TRAIN_SEED=str(seed))
        env.update(E055_EARLY_MTP="0", RETR_SHARDS="103", RETR_BITS="25")
        env.pop("STEP_LIMIT", None)
        if run.is_relative_to(recipe):
            parser.error("choose an output directory outside the e060 source folder")
        run.mkdir(parents=True, exist_ok=False)
        shutil.copytree(recipe / "src", run / "source", ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("launch.py", "course_log.py"):
            shutil.copy2(recipe / name, run / name)
        config = dict(main_steps=main_steps, checks=checks, seed=seed, data=str(data), gpus=2,
                      start="random", warmup="synthetic", retrieval_shards=103, retrieval_bits=25, early_mtp=False, validation_tokens=10_000_000)
        (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        script = [str(run / "source" / "train_gpt.py")]
        log_name = "console.txt"
    log = run / log_name
    print(f"Run directory: {run}\nLog: {log}", flush=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", *script]
    with log.open("a") as out:
        result = subprocess.run(cmd, cwd=run, env=env, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-3500:], file=sys.stderr)
    elif not args.verify:
        package(run, run / "training.txt", result.returncode)
        print(run / "training.txt", flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
