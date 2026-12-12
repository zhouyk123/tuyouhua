"""Verify the exact course FineWeb shard set, format and contents."""
import argparse
import hashlib
import struct
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "metadata/course.sha256"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    folder = ap.parse_args().directory
    refs = {n: h for h, n in (line.split() for line in MANIFEST.read_text().splitlines())}
    names = {f"fineweb_train_{i:06d}.bin" for i in range(1,104)} | {"fineweb_val_000000.bin"}
    if refs.keys() != names:
        raise SystemExit("Invalid reference manifest")
    actual = {p.name for p in folder.glob("*.bin")}
    if actual != names:
        raise SystemExit(f"Missing {sorted(names-actual)}; unexpected {sorted(actual-names)}")
    total = 0
    for name in sorted(names):
        p = folder/name
        with p.open("rb") as f:
            header = f.read(1024)
            if len(header) != 1024:
                raise SystemExit(f"Truncated header: {name}")
            magic, version, count = struct.unpack_from("<iii", header)
            if (magic, version) != (20240520,1) or count <= 0 or p.stat().st_size != 1024+2*count:
                raise SystemExit(f"Invalid header or size: {name}")
            digest = hashlib.sha256(header)
            for block in iter(lambda: f.read(4<<20), b""):
                digest.update(block)
            if digest.hexdigest() != refs[name]:
                raise SystemExit(f"SHA-256 mismatch: {name}")
        total += p.stat().st_size
    print(f"PASS: {len(names)} course shards, {total:,} bytes; headers and SHA-256 match.")

if __name__ == "__main__":
    main()
