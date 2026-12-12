"""Fuse tokenizer normalization and both causal n-gram hashes into a single host pass."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch


@lru_cache(maxsize=None)
def compiled_hash(channel_rows, striped):
    source = Path(__file__).with_name("ngram_rows.cpp")
    with TemporaryDirectory(prefix="course-ngram-") as directory:
        library = Path(directory) / "rows.so"
        subprocess.run(["c++", "-O3", "-std=c++20", "-shared", "-fPIC",
                        f"-DCHANNEL_ROWS={channel_rows}", f"-DSTRIPED_ROWS={int(striped)}",
                        str(source), "-o", str(library)], check=True)
        fill = ctypes.CDLL(str(library)).fill_rows
    fill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
    fill.restype = ctypes.c_int
    return fill


def normalized_rows(tokens, classes, channel_rows, *, striped=False):
    if tokens.ndim != 1:
        raise ValueError("Expected a flat token sequence")
    if striped and channel_rows % 4:
        raise ValueError("Each n-gram channel must divide evenly across four logical ranks")
    tokens = tokens.to(device="cpu", dtype=torch.int32).contiguous()
    assert classes.device.type == "cpu" and classes.is_contiguous() and classes.dtype == torch.int32
    result = torch.empty(tokens.numel() * 2, dtype=torch.int32, device="cpu")
    status = compiled_hash(channel_rows, striped)(tokens.data_ptr(), classes.data_ptr(), classes.numel(),
                                                  tokens.numel(), result.data_ptr())
    if status:
        raise ValueError("Token outside the normalization table")
    return result
