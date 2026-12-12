"""Data loading: FineWeb .bin shards -> BOS-aligned varlen batches, plus the n-gram table row ids."""
import glob
import itertools
import os
import threading
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

import torch
import torch.distributed as dist
from torch import Tensor

from track_1_short.config import VIRTUAL_SEQ_CAP
from track_1_short.model.layers import next_multiple_of_n
from track_1_short.ngram_table import ngram_row_ids
from track_1_short.perf.pinned_batches import PinnedBatchStaging
from track_1_short.schedule import TrainingSchedule

HEADER_BYTES = 256 * 4
# Parallel pread threads for a shard read. The first training shard and every validation shard are read
# on the clock; one thread's readinto leaves the page cache / disk bandwidth underused (record #360).
SHARD_READ_THREADS = 4


def pread_parallel(fd: int, out: np.ndarray, offset: int, nbytes: int) -> int:
    """Read nbytes at `offset` of fd into `out` (a contiguous array of exactly nbytes), split
    SHARD_READ_THREADS ways over disjoint byte ranges. Returns the bytes read (short on EOF)."""
    view = memoryview(out).cast("B")
    assert len(view) == nbytes, f"buffer holds {len(view)} bytes, reading {nbytes}"

    def read_range(lo: int, hi: int) -> int:
        start = lo
        while lo < hi:
            n = os.preadv(fd, [view[lo:hi]], offset + lo)
            if n == 0:
                break  # EOF
            lo += n
        return lo - start

    edges = [(nbytes * i) // SHARD_READ_THREADS for i in range(SHARD_READ_THREADS + 1)]
    with ThreadPoolExecutor(SHARD_READ_THREADS) as pool:
        return sum(pool.map(read_range, edges, edges[1:]))


def _load_data_shard(file: Path, buf: Tensor | None = None, max_tokens: int | None = None):
    """`buf`: a pinned shard slot of the timed loader, filled in place of a fresh pinned allocation."""
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) if max_tokens is None else max_tokens # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True) if buf is None else buf[:num_tokens] # avoid pin_memory copy by @YouJiacheng
        # straight into the array: avoids a bytes->array copy (@YouJiacheng)
        nbytes = pread_parallel(f.fileno(), tokens.numpy(), HEADER_BYTES, 2 * num_tokens)
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens


def read_val_prefix(filename_pattern: str, slot: Tensor) -> Tensor:  # the validation prefix into a pinned slot
    return _load_data_shard(Path(sorted(glob.glob(filename_pattern))[0]), slot, max_tokens=slot.numel())

BOS_ID = 50256


class Batch(NamedTuple):
    inputs: Tensor         # [T] int32, device
    targets: Tensor        # [T] int64, device
    cum_seqlens: Tensor    # [max_num_docs] int32, device
    ngram_ids: Tensor      # [2T] int32 n-gram table rows (ngram_row_ids), device: the forward's cache lookup
    ngram_ids_cpu: np.ndarray  # the same, host: the row-pull want lists are built from it
    targets_cpu: Tensor    # host copy: the sampled-softmax candidate build reads targets without a D2H
    inputs_cpu: np.ndarray  # host copy: the value_embeds row-pull want lists are built from it
    docs: tuple | None = None  # (shard tokens, every rank's document starts, ends): checked against the online retrieval plan

# Rows of the packed cu_seqlens table per local batch size (tokens per rank); 40960 is the batch-20 taper.
TRAIN_MAX_NUM_DOCS = {16384: 64, 32768: 96, 40960: 128, 49152: 128}
if int(os.environ.get("WORLD_SIZE", "8")) in (2,4):
    # Same global batches on 4 ranks: each rank holds twice the tokens, so twice the documents.
    TRAIN_MAX_NUM_DOCS = {32768: 128, 65536: 192, 81920: 256, 98304: 256}


def cu_seqlens_rows(tokens_per_rank: int) -> int:
    """Length of the packed cu_seqlens table for a batch of this many tokens per rank (a fixed shape,
    so the compiled model and its CUDA graphs see one shape per batch size)."""
    return TRAIN_MAX_NUM_DOCS.get(tokens_per_rank, next_multiple_of_n(tokens_per_rank // 300, n=128))

class Shard:
    def __init__(self, tokens: Tensor, world_size: int = 1):
        self.tokens = tokens
        self.size = tokens.numel()
        self.world_size = world_size
        self.i = 0

        # Partial index now, full index async
        self.bos_idx = (tokens[:6_000_000] == BOS_ID).nonzero(as_tuple=True)[0].to(torch.int64).cpu().numpy()
        self._full_idx = None
        self._ready = threading.Event()
        self._loader_thread = threading.Thread(target=self._scan)
        self._loader_thread.start()

    def _scan(self):
        self._full_idx = (self.tokens == BOS_ID).nonzero(as_tuple=True)[0].to(torch.int64).cpu().numpy()
        self._ready.set()

    def _maybe_switch(self):
        # Switch to full index as soon as async scan completes
        if self.bos_idx is not self._full_idx and self._ready.is_set():
            self._loader_thread.join()
            self.bos_idx = self._full_idx

    def next_batch(self, num_tokens_local: int, max_seq_len: int):
        self._maybe_switch()
        n = len(self.bos_idx)
        starts = [[] for _ in range(self.world_size)]
        ends = [[] for _ in range(self.world_size)]

        idx = self.i
        for r in range(self.world_size):
            cur_len = 0
            while cur_len <= num_tokens_local:
                if idx + 1 >= n and self.bos_idx is not self._full_idx:  # the partial index ran out: wait for the full one
                    self._loader_thread.join()
                    self.bos_idx = self._full_idx
                    n = len(self.bos_idx)
                if idx >= n:
                    raise StopIteration("Insufficient BOS ahead; hit tail of shard.")
                cur = self.bos_idx[idx]
                starts[r].append(cur)
                idx += 1
                end = min(self.bos_idx[idx] if idx < n else self.size,
                          cur + max_seq_len,
                          cur + num_tokens_local - cur_len + 1)
                ends[r].append(end)
                cur_len += end - cur

            assert cur_len == num_tokens_local + 1
        self.i = idx
        return starts, ends

    @staticmethod
    def load_async(file: Path, world_size: int = 1, buf: Tensor | None = None):
        """Returns getter function for async shard loading"""
        result = Future()
        def load():
            try:
                tokens = _load_data_shard(file, buf)
                result.set_result(Shard(tokens, world_size))
            except Exception as exc:
                result.set_exception(exc)
        thread = threading.Thread(target=load)
        thread.start()
        def get():
            thread.join()
            return result.result()
        return get

def split_attention_segments(cum_lengths: Tensor, cap: int) -> Tensor:
    """Document ends (cumulative) -> attention-segment ends, with a boundary every `cap` tokens inside
    each document. Only attention sees the extra boundaries; the tokens are unchanged."""
    ends = [end for start, stop in pairwise([0, *cum_lengths.tolist()])
            for end in (*range(start + cap, stop, cap), stop)]
    return torch.tensor(ends, dtype=cum_lengths.dtype)

def distributed_data_generator(filename_pattern: str, num_tokens: int, max_seq_len: int, staging: PinnedBatchStaging,
                               align_to_bos: bool = True, shard_slots: list[Tensor] | None = None, want_shard=None,
                               first_tokens: Tensor | None = None, first_shard=None):
    # align_to_bos: each sequence begins with Beginning of Sequence token, sequences truncated to max_seq_len
    # staging: the pinned slots every batch's H2D copies go through (perf/pinned_batches.py)
    # shard_slots: pinned shard buffers, used round-robin instead of a fresh pinned allocation per shard
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert num_tokens % world_size == 0, "Batch size must be divisible by world size"

    files = [Path(file) for file in sorted(glob.glob(filename_pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {filename_pattern}")

    file_iter = iter(files)  # Use itertools.cycle(files) for multi-epoch training
    slots = itertools.cycle(shard_slots) if shard_slots else None
    next_slot = lambda: next(slots) if slots else None
    if first_shard is not None:
        if not align_to_bos or first_tokens is not None:
            raise ValueError("A prefetched shard is only supported by the BOS-aligned training loader")
        # The prefetched training shard already owns the first file and pinned slot.
        next(file_iter)
        next_slot()
        shard = first_shard()
        tokens = shard.tokens
    else:
        tokens = _load_data_shard(next(file_iter), next_slot()) if first_tokens is None else first_tokens
        if align_to_bos:
            shard = Shard(tokens, 4)
    current = 0  # the current shard; want_shard(j): preload shard j once shard j - 1 is current
    if align_to_bos:
        next_shard_getter = Shard.load_async(next(file_iter), 4, next_slot())
    else:
        pos = 0  # for unaligned case

    while True:
        num_tokens_local = num_tokens // world_size
        max_num_docs = cu_seqlens_rows(num_tokens_local)

        if align_to_bos:
            try:
                seq_starts, seq_ends = shard.next_batch(num_tokens // 4, max_seq_len)

            except StopIteration:
                # This shard is exhausted, load the next one in the next loop iteration.
                shard = next_shard_getter() if next_shard_getter else Shard(_load_data_shard(next(file_iter), next_slot()), 4)
                tokens = shard.tokens
                current, next_shard_getter = current + 1, None
                try:
                    if want_shard is None or want_shard(current + 1):
                        next_shard_getter = Shard.load_async(next(file_iter), 4, next_slot())
                except StopIteration:
                    pass  # no more shards to preload
                continue

            # Four fixed logical batches. Each keeps its own final next-token label.
            groups = 4 // world_size
            pieces, lengths = [], []
            for slot in range(rank * groups, (rank + 1) * groups):
                spans = list(zip(seq_starts[slot], seq_ends[slot]))
                pieces.append(torch.cat([tokens[i:j] for i, j in spans]))
                lengths.extend(j - i for i, j in spans)
                lengths[-1] -= 1
            _inputs = torch.cat([piece[:-1] for piece in pieces])
            _targets = torch.cat([piece[1:] for piece in pieces])
            cum_lengths = torch.tensor(lengths).cumsum(0)
            docs = (tokens.numpy(), seq_starts, seq_ends)
            if max_seq_len > VIRTUAL_SEQ_CAP:
                cum_lengths = split_attention_segments(cum_lengths, VIRTUAL_SEQ_CAP)
                assert len(cum_lengths) < max_num_docs, f"{len(cum_lengths)} attention segments overflow the {max_num_docs}-row cu_seqlens table"

        else:
            if pos + num_tokens + 1 >= len(tokens):  # should not occur for val data
                tokens, pos = _load_data_shard(next(file_iter), next_slot()), 0

            pos_local = pos + rank * num_tokens_local
            buf = tokens[pos_local: pos_local + num_tokens_local + 1]
            _inputs = buf[:-1].view(num_tokens_local, )
            _targets = buf[1:].view(num_tokens_local, )

            cum_lengths = torch.nonzero(_inputs == BOS_ID)[:, 0]
            pos += num_tokens
            docs = None


        _cum_lengths = torch.full((max_num_docs,), num_tokens_local)
        _cum_lengths[0] = 0
        _cum_lengths[1:len(cum_lengths) + 1] = cum_lengths

        # Cast to int32 on CPU before transfer to avoid dtype conversion during .to()
        _inputs = _inputs.to(dtype=torch.int32)
        _targets = _targets.to(dtype=torch.int64)
        _cum_lengths = _cum_lengths.to(dtype=torch.int32)
        if align_to_bos and groups > 1:
            blocks = [ngram_row_ids(x).view(2, -1) for x in _inputs.chunk(groups)]
            _ngram_ids = torch.cat(blocks, dim=1).flatten()
        else:
            _ngram_ids = ngram_row_ids(_inputs)
        inputs, targets, cum_seqlens, ngram_ids = staging.upload(_inputs, _targets, _cum_lengths, _ngram_ids)

        new_params = yield Batch(
            inputs=inputs,
            targets=targets,
            cum_seqlens=cum_seqlens,
            ngram_ids=ngram_ids,
            ngram_ids_cpu=_ngram_ids.numpy(),
            targets_cpu=_targets,
            inputs_cpu=_inputs.numpy(),
            docs=docs,
        )

        if new_params is not None:
            # makes it possible for generator to receive new (num_tokens, max_seq_len) via .send()
            num_tokens, max_seq_len = new_params
            assert num_tokens % world_size == 0, "Num tokens must be divisible by world size"


def synthetic_batches(global_tokens, max_seq_len, staging, env):
    """Generator with the same shapes and dtypes as either formal loader."""
    generator = torch.Generator().manual_seed(2233 + env.rank)
    while True:
        n = global_tokens // env.world_size
        seq = torch.randint(0, 4096, (n + 1,), generator=generator, dtype=torch.int32)
        spacing = min(896, max_seq_len) if max_seq_len > 0 else 896
        seq[::spacing] = BOS_ID
        x, y = seq[:-1], seq[1:].long()
        offsets = torch.arange(0, n, spacing, dtype=torch.int32)
        cu = torch.full((cu_seqlens_rows(n),), n, dtype=torch.int32)
        cu[:len(offsets)] = offsets
        ids = ngram_row_ids(x)
        uploaded = staging.upload(x, y, cu, ids)
        params = yield Batch(*uploaded, ids.numpy(), y, x.numpy())
        if params is not None:
            global_tokens, max_seq_len = params


class ScheduledBatches:
    """Training batches by step, over the sequence of steps a run trains (one microbatch per step).

    The batch geometry (tokens, max sequence length) of each step comes from the schedule and is sent to
    the loader when it changes. Batches are fetched in step order and held until taken, so peek() can
    look ahead: the sampled-softmax candidate build peeks one step ahead, the row prefetch up to
    MAX_CYCLE_STEPS + PREP_SLACK_STEPS (perf/row_prefetch.py). `steps` is range(total_steps) for the
    timed run and the sampled, non-consecutive steps for warmup. `on_fetch(step, batch)` sees every batch as it
    is fetched (the online retrieval cache submits the step's job).
    """
    def __init__(self, loader, schedule: TrainingSchedule, steps: Sequence[int], on_fetch=None):
        self.loader = loader
        self.on_fetch = on_fetch
        self.schedule = schedule
        self.steps = list(steps)
        stage, _ = schedule.lookup(0)
        self.geometry = (stage.batch_size, stage.train_max_seq_len)  # what the loader was created with
        self.next_index = 0  # position in `steps` of the next batch to fetch
        self.ahead: dict[int, Batch] = {}  # step -> batch, fetched and not yet taken, in step order

    def _fetch_next(self):
        step = self.steps[self.next_index]
        self.next_index += 1
        stage, _ = self.schedule.lookup(step)
        geometry = (stage.batch_size, stage.train_max_seq_len)
        new_params = geometry if geometry != self.geometry else None
        self.geometry = geometry
        self.ahead[step] = self.loader.send(new_params)
        if self.on_fetch is not None:
            self.on_fetch(step, self.ahead[step])

    def peek(self, step: int) -> Batch:
        while step not in self.ahead:
            assert self.next_index < len(self.steps) and self.steps[self.next_index] <= step, f"step {step} is not ahead"
            self._fetch_next()
        return self.ahead[step]

    def take(self, step: int) -> Batch:
        batch = self.peek(step)
        assert next(iter(self.ahead)) == step, f"step {step} taken out of order"
        del self.ahead[step]
        return batch
