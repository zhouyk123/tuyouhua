"""Query the corpus-only exact-count experts over every possible prompt continuation."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _histogram():
    with tempfile.TemporaryDirectory(prefix="ai-prompt-") as folder:
        library = Path(folder) / "histogram.so"
        subprocess.run(["c++", "-O3", "-march=native", "-std=c++17", "-fPIC", "-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(library)], check=True)
        fn = ctypes.CDLL(str(library)).histogram
    p, i = ctypes.c_void_p, ctypes.c_int
    fn.argtypes = [p, ctypes.c_size_t, p, i, i, p, i, i, p, p]
    fn.restype = None
    return fn


class PromptCounts:
    def __init__(self, train_files, exclude, world_size=4, corpus_shards=None, *, max_order=8):
        if max_order not in (8, 10, 14):
            raise ValueError(f"Unsupported corpus context length: {max_order}")
        self.max_order = max_order
        files = sorted(map(Path, train_files))[exclude:][:corpus_shards]
        if not files or any(not f.name.startswith("fineweb_train_") for f in files):
            raise ValueError("Expected original FineWeb training shards")
        self.parts = []
        for rank in range(world_size):
            streams = []
            for f in files[rank::world_size]:
                with f.open("rb") as handle:
                    magic, version, n = struct.unpack("<iii", handle.read(12))
                if (magic, version) != (20240520, 1) or n <= 0 or f.stat().st_size != 1024 + n * 2:
                    raise ValueError(f"Invalid training shard {f}")
                streams.append(np.memmap(f, dtype="<u2", mode="r", offset=1024, shape=(n,)))
            left = np.empty(0, dtype=np.uint16)
            for j, x in enumerate(streams):
                right = int(streams[j + 1][0]) if j + 1 < len(streams) else -1
                self.parts.append((x, left, right))
                left = np.concatenate((left, x[1 - max_order:]))[1 - max_order:].copy()
        self.workers = min(len(self.parts), 24, len(os.sched_getaffinity(0)))

    def corpus_distribution(self, prefix):
        x = np.asarray(prefix).reshape(-1)[-self.max_order:]
        if np.any((x < 0) | (x >= 50257)):
            raise ValueError("Invalid GPT-2 prefix token")
        eos = np.flatnonzero(x == 50256)
        x = np.ascontiguousarray(x[int(eos[-1]):] if len(eos) else x, dtype=np.uint16)
        totals = np.zeros(self.max_order, dtype=np.int64)
        counts = np.zeros((self.max_order, 50304), dtype=np.int64)
        if len(x) < 1:
            return totals, counts
        histogram = _histogram()

        def partial(parts):
            n, c = np.zeros_like(totals), np.zeros_like(counts)
            for tokens, left, right in parts:
                histogram(tokens.ctypes.data, tokens.size, left.ctypes.data, left.size, right,
                          x.ctypes.data, x.size, self.max_order, n.ctypes.data, c.ctypes.data)
            return n, c

        with ThreadPoolExecutor(self.workers) as pool:
            for n, c in pool.map(partial, (self.parts[k::self.workers] for k in range(self.workers))):
                totals += n
                counts += c
        return totals, counts
