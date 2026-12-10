"""Launch the saved e047 training recipe on two or four local GPUs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, choices=(2, 4), default=2, help='Local training processes')
    parser.add_argument('--data', type=Path, help='Directory containing the course FineWeb shards')
    parser.add_argument('--run-dir', type=Path, required=True, help='A new output directory')
    parser.add_argument('--smoke', action='store_true', help='Two training steps and one validation batch')
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / 'config.yaml').read_text())
    # The checked-in recipe defines a global batch for each stage.
    for key in ('micro_batch', 'validation_micro_batch'):
        global_sequences = cfg[key] * cfg['world_size']
        if global_sequences % args.gpus:
            parser.error(f'{key} cannot be split evenly over {args.gpus} GPUs')
        cfg[key] = global_sequences // args.gpus
    cfg['world_size'] = args.gpus
    data = (args.data or Path(os.environ.get('FINEWEB_DIR', HERE.parent / cfg['data']))).resolve()
    for name in ('fineweb_train_000001.bin', 'fineweb_val_000000.bin'):
        if not (data / name).is_file():
            parser.error(f'Missing shard: {data / name}')
    cfg['data'] = str(data)
    if args.smoke:
        cfg.update(steps=2, timing_skip=0, save_final_checkpoint=False,
                   validation_tokens=cfg['world_size'] * cfg['validation_micro_batch'] * cfg['validation_length'])

    run = args.run_dir.resolve()
    if run.exists():
        parser.error(f'Output directory already exists: {run}')
    run.mkdir(parents=True)
    source = run / 'source'
    shutil.copytree(HERE / 'src', source, ignore=shutil.ignore_patterns('__pycache__'))
    (run / 'checkpoints').mkdir()
    (run / 'config.resolved.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc-per-node={args.gpus}',
               str(source / 'train.py'), str(run)]
    (run / 'manifest.json').write_text(json.dumps(dict(command=command, python=sys.version,
                                                        seed=cfg['seed'], smoke=args.smoke), indent=2))
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', SPEEDRUN_SOURCE=str(source))
    env.setdefault('OMP_NUM_THREADS', '2')
    env.setdefault('NCCL_DEBUG', 'WARN')
    print(f'Run directory: {run}\nTraining log: {run / "training.txt"}', flush=True)
    with (run / 'preflight.txt').open('w') as log:
        subprocess.run([sys.executable, str(HERE / 'tests/check_auxiliary_head.py')], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    with (run / 'training.txt').open('w') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print((run / 'summary.json').read_text())


if __name__ == '__main__':
    main()
