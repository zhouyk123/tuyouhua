"""Fetch pinned FineWeb shards and publish each only after SHA-256 verification."""
import argparse
import hashlib
import subprocess
from pathlib import Path
from verify_data import MANIFEST

REV = "889765ea1f903759787add96995d81171b632d0c"
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4<<20), b""): h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    folder=ap.parse_args().directory
    folder.mkdir(parents=True,exist_ok=True)
    for line in MANIFEST.read_text().splitlines():
        sha,name=line.split()
        dest=folder/name
        if dest.exists():
            if digest(dest)==sha: continue
            raise SystemExit(f"Existing file differs: {dest}. Move it aside and retry.")
        partial=dest.with_suffix(".bin.part")
        for host in ("huggingface.co","hf-mirror.com"):
            if partial.exists() and digest(partial)==sha:
                partial.replace(dest); break
            url=f"https://{host}/datasets/kjj0/fineweb10B-gpt2/resolve/{REV}/{name}?download=true"
            r=subprocess.run(["curl","--fail","--location","--retry","2","--connect-timeout","15","--speed-time","60","--speed-limit","1024","--continue-at","-","--output",str(partial),url])
            if r.returncode: continue
            if digest(partial)==sha:
                partial.replace(dest); break
            partial.unlink()
        else: raise SystemExit(f"Download failed: {name}. Rerun to resume.")
        print("OK",name,flush=True)

if __name__=="__main__": main()
