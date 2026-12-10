from pathlib import Path
import numpy as np
import torch


def read_shard(path):
    header = np.fromfile(path, dtype='<i4', count=256)
    if (len(header) != 256 or tuple(header[:2]) != (20240520, 1)
            or path.stat().st_size != 1024 + 2 * int(header[2])):
        raise ValueError(f'Invalid FineWeb shard: {path}')
    return np.memmap(path, mode='r', offset=1024, dtype='<u2')


def batch_cursor(paths, local, world, consumed):
    """Locate the next global microbatch, dropping each shard's short tail."""
    if consumed < 0:
        raise ValueError('Negative data cursor')
    stride = local * world
    for index, path in enumerate(paths):
        available = (len(read_shard(Path(path))) - 1) // stride
        if consumed < available:
            return index, consumed * stride
        consumed -= available
    raise ValueError('Data cursor exceeds the available shards')


def batches(paths, micro, length, rank, world, device, skip_batches=0):
    local = micro * length
    stride = world * local
    paths = list(paths)
    index, first = batch_cursor(paths, local, world, skip_batches) if skip_batches else (0, 0)
    for path in paths[index:]:
        tokens = read_shard(Path(path))
        for start in range(first, len(tokens) - stride, stride):
            offset = start + rank * local
            seq = torch.from_numpy(tokens[offset:offset + local + 1].astype(np.int64)).to(device)
            yield seq[:-1].view(micro, length), seq[1:].view(micro, length)
        first = 0


def aligned_batches(paths, micro, length, rank, world, device, eos, skip_batches=0, with_offsets=False, max_gap=None, align_batches=None):
    """Choose disjoint training windows starting at document boundaries."""
    from bisect import bisect_left
    batch = micro * world
    prior_batches = 0
    for path in paths:
        tokens = read_shard(Path(path))
        ends = np.flatnonzero(tokens == eos).tolist()
        cursor = 0
        starts = []
        while cursor + length < len(tokens):
            index = bisect_left(ends, cursor)
            use_eos = align_batches is None or prior_batches + len(starts)//batch < align_batches
            start = cursor
            if use_eos and index < len(ends) and (max_gap is None or ends[index]-cursor <= max_gap):
                start = ends[index]
            elif max_gap is None and use_eos:
                break
            if start+length >= len(tokens):
                break
            starts.append(start)
            cursor = start + length
        available = len(starts)//batch
        prior_batches += available
        if skip_batches >= available:
            skip_batches -= available
            continue
        offsets = np.arange(length+1)
        for index in range(skip_batches, available):
            start = index*batch + rank*micro
            rows = np.array(starts[start:start+micro])
            data = torch.from_numpy(tokens[rows[:,None]+offsets].astype(np.int64)).to(device)
            x, y = data[:, :-1].contiguous(), data[:, 1:].contiguous()
            if with_offsets:
                yield x, y, path, starts[index*batch], rows
            else:
                yield x, y
        skip_batches = 0


def batches_consumed(steps, cfg):
    """Count global base microbatches, including all completed curriculum stages."""
    base = cfg['accumulation']
    count, previous = 0, 0
    for end, repeats in cfg.get('batch_stages', []):
        assert end > previous and repeats >= 1
        count += max(0, min(end, steps) - previous) * repeats
        if steps <= end:
            return count * base
        previous = end
    return (count + (steps-previous)*cfg.get('final_batch_repeats',1)) * base


def batch_repeats(step, cfg):
    for end, repeats in cfg.get('batch_stages', []):
        if step <= end:
            return repeats
    return cfg.get('final_batch_repeats',1)
