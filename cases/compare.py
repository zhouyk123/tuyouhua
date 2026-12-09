"""Compare a four-rank run with the course ctx1024 reference."""
import argparse
import csv
import math
import re
from pathlib import Path
from statistics import mean

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("steps", type=int, choices=(100, 500))
parser.add_argument("log", type=Path)
args = parser.parse_args()
with Path(__file__).with_name("ctx1024-reference.csv").open() as f:
    ref = {int(r["step"]): float(r["train_loss"]) for r in csv.DictReader(f)}
rows = []
for line in args.log.read_text().splitlines():
    m = re.fullmatch(r"step:(\d+)/(\d+) train_loss:(\S+)", line.strip())
    if m:
        i, planned, loss = m.groups()
        rows.append((int(i), int(planned), float(loss)))
if [i for i, _, _ in rows] != list(range(1,args.steps+1)) or any(
        planned != args.steps or not math.isfinite(v) for _,planned,v in rows):
    raise SystemExit("Incomplete or inconsistent short-run log")
actual = {i: v for i, _, v in rows}
ok = True
for end in [100] + ([500] if args.steps == 500 else []):
    window = range(end-19, end+1)
    a, b = (mean(d[i] for i in window) for d in (actual, ref))
    print(f"step {end}: train_loss={actual[end]:.8f} reference={ref[end]:.8f}; "
          f"last 20 mean={a:.6f} reference={b:.6f} delta={a-b:+.6f}")
    ok &= abs(a-b) <= 0.05
if not ok:
    raise SystemExit("REVIEW: absolute 20-step mean difference exceeds 0.05")
print("PASS: compared training-loss windows are within 0.05")
