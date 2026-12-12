"""The in-document cache as chain links. Per position and context length k (0: the document so far): of the earlier
positions of its document with the same last k tokens, the share the target followed, weighted by bins of their count."""
import torch
import triton
import triton.language as tl

ORDERS, EDGES, BOS, P, B = (0, 1, 2, 3, 4, 8, 16), (1, 2, 3, 5, 9, 17), 50256, 134217689, 1103515245
NBINS = len(EDGES) + 1


@triton.jit
def _local_max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _last_group_start(keys, ends, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(keys + i, mask=i < n, other=0)
    prev = tl.load(keys + i - 1, mask=(i > 0) & (i < n), other=0)
    first = tl.where((i < n) & ((i == 0) | (x != prev)), i, -1)
    tl.store(ends + tl.program_id(0), tl.max(first, axis=0))


@triton.jit
def _scatter_ranks(keys, indices, starts, out, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    i = block * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(keys + i, mask=i < n, other=0)
    prev = tl.load(keys + i - 1, mask=(i > 0) & (i < n), other=0)
    first = tl.where((i < n) & ((i == 0) | (x != prev)), i, -1)
    carry = tl.load(starts + block - 1, mask=block > 0, other=0)
    start = tl.maximum(tl.associative_scan(first, 0, _local_max), carry)
    dst = tl.load(indices + i, mask=i < n, other=0)
    tl.store(out + dst, i - start, mask=i < n)


def _ranks(key):
    # A stable sort preserves the time order within every identical-key run.
    ks, order = torch.sort(key, stable=True)
    rank = torch.empty_like(order)
    n = key.numel()
    if not n:
        return rank
    blocks = triton.cdiv(n, 512)
    ends = torch.empty(blocks, dtype=torch.int32, device=key.device)
    _last_group_start[(blocks,)](ks, ends, n, BLOCK=512)
    starts = torch.cummax(ends, 0).values
    _scatter_ranks[(blocks,)](ks, order, starts, rank, n, BLOCK=512)
    return rank


@torch.no_grad()
def doc_components(x, y, first, edges, norm):  # per order: (q, the count's bin or -1, the bin count)
    x, y, idx = x.long(), y.long(), torch.arange(len(x), device=x.device)
    boundaries = (x == BOS) | first
    seg = torch.cumsum(boundaries.long(), 0)
    group_starts = torch.where(boundaries, idx, 0)
    off, h, out = idx - torch.cummax(group_starts, 0).values, torch.zeros_like(x), []
    for k in range(max(ORDERS) + 1):  # h: a hash of the last k tokens (mod a 27-bit prime); contexts: (document, h)
        if k in ORDERS:
            ctx = torch.where(off >= k - 1, seg * P + h, -1 - idx)
            cnt, hit = _ranks(ctx), _ranks(ctx * 65536 + y)
            out.append((hit / cnt.clamp_min(1), torch.where(cnt > 0, torch.bucketize(cnt, edges, right=True), -1), NBINS))
        h = (h * B + torch.roll(x, k) + 1) % P
    # Suffixes use normalized context only. Votes still predict original GPT-2 IDs.
    folded = norm[x].long()
    prior = torch.roll(folded, 1)
    prior2 = torch.roll(folded, 2)
    keys = ((1, folded), (2, folded * B + prior),
            (3, (folded * B % P + prior) * B + prior2),
            (3, prior2 * B + folded))
    for k, signature in keys:
        ctx = torch.where(off >= k-1, seg * P + signature % P, -1-idx)
        cnt, hit = _ranks(ctx), _ranks(ctx * 65536 + y)
        buckets = torch.where(cnt > 0, torch.bucketize(cnt, edges, right=True), -1)
        out.append((hit / cnt.clamp_min(1), buckets, NBINS))
    return out


class DocChain:  # one rank's links over [its validation chunks, its kept fit steps of S tokens], a CUDA graph on a stream
    def __init__(self, n_val, chunk, n_fit, S, device, norm):
        i = torch.arange(n_val + n_fit, device=device)
        self.n_val, self.chunk, self.first = n_val, chunk, torch.where(i < n_val, i % chunk, (i - n_val) % S) == 0
        self.x, self.y = torch.zeros(2, len(i), dtype=torch.int32, device=device)
        self.edges, self.stream, self.graph = torch.tensor(EDGES, device=device), torch.cuda.Stream(device), torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self.stream):
            doc_components(self.x, self.y, self.first, self.edges, norm)  # warm, before the capture
        with torch.cuda.graph(self.graph, stream=self.stream, capture_error_mode="thread_local"):
            self.out = doc_components(self.x, self.y, self.first, self.edges, norm)

    def launch(self, val_tokens, offsets, f_tok, f_tgt):
        x = [val_tokens[o:o + self.chunk] for o in offsets] + [f_tok]
        y = [val_tokens[o + 1:o + self.chunk + 1] for o in offsets] + [f_tgt]
        self.launch_blocks(x, y)

    def launch_blocks(self, tokens, targets):
        """Fill the preallocated graph with either the fit or validation blocks."""
        self.stream.wait_stream(torch.cuda.current_stream(self.x.device))
        with torch.cuda.stream(self.stream):
            torch.cat(tokens, out=self.x)
            torch.cat(targets, out=self.y)
            self.graph.replay()
        for block in (*tokens, *targets):
            block.record_stream(self.stream)

    def part(self, c=None):  # the links of validation chunk c, or (None) of the fit positions
        torch.cuda.current_stream(self.x.device).wait_stream(self.stream)
        s = slice(self.n_val, None) if c is None else slice(c * self.chunk, (c + 1) * self.chunk)
        return [(q[s], g[s], n) for q, g, n in self.out]
