"""Two strictly causal continuation distributions from the LM hidden states."""
import numpy as np
import torch
import triton
import triton.language as tl

WINDOW = 512
BINS = 16


@triton.jit
def _vote(sim, tokens, targets, prob1, prob2, group, W: tl.constexpr):
    pos = tl.program_id(0)
    j = tl.arange(0, W)
    q = pos % W
    base = pos - q
    # A key at position i votes for the next *observed* input x[i+1].
    # Exclude i>=q, including the query itself, and all previous documents.
    start = tl.max(tl.where((j <= q) & (tl.load(tokens + base + j) == 50256), j, 0), 0)
    ok = (j >= start) & (j < q)
    match = tl.load(sim + pos * W + j).to(tl.float32)
    best = tl.max(tl.where(ok, match, -2.), 0)
    next_id = tl.load(tokens + base + j + 1, mask=ok, other=-1)
    hit = next_id == tl.load(targets + pos)
    distance = (q-j).to(tl.float32)
    for mode in tl.static_range(2):
        if mode == 0:
            logw = (match - best) * 14. - distance / 160.
        else:
            logw = (match - best) * 38.
        w = tl.exp(tl.where(ok, logw, -1.e5))
        p = tl.sum(tl.where(hit, w, 0.), 0) / tl.maximum(tl.sum(w, 0), 1.e-12)
        if mode == 0:
            tl.store(prob1 + pos, p)
        else:
            tl.store(prob2 + pos, p)
    bucket = tl.minimum(15, tl.maximum(0, (best * 20).to(tl.int32) - 4))
    tl.store(group + pos, tl.where(q > start, bucket, -1))


def neighbors(h, x, y):
    # Each block stays inside one 32768-token training group or one validation chunk.
    assert x.numel() % WINDOW == 0 and len(x) == len(y) == len(h)
    soft, sharp = torch.empty(2, len(h), device=h.device)
    group = torch.empty(len(h), device=h.device, dtype=torch.int32)
    # Bound the intermediate matrix even when the gate trains on >1M rows.
    for start in range(0, len(h), WINDOW * 128):
        s = slice(start, start+WINDOW*128)
        keys = torch.nn.functional.normalize(h[s].float(), dim=-1).bfloat16().view(-1, WINDOW, 512)
        dots = torch.bmm(keys, keys.transpose(1,2))
        _vote[(len(h[s]),)](dots, x[s].contiguous(), y[s].contiguous(), soft[s], sharp[s], group[s], W=WINDOW, num_warps=2)
    return [(soft, group, BINS), (sharp, group, BINS)]


def prefix_votes(h, prefix, vocab):
    """Full-vocabulary generation and independent audit without any targets."""
    size = (len(prefix) - 1) % WINDOW + 1
    ids = np.asarray(prefix[-size:])
    bos = np.flatnonzero(ids == 50256)
    start = int(bos[-1]) if len(bos) else 0
    if start == size-1:
        return [(np.zeros(vocab), -1, BINS)] * 2
    features = torch.nn.functional.normalize(h[-size:][start:].float(), dim=-1).bfloat16()
    cos = (features[-1:] @ features[:-1].T).flatten().float()
    top = cos.max()
    bucket = min(15, max(0, int(top*20)-4))
    distance = torch.arange(len(cos),0,-1,device=h.device)
    result = []
    for logits in (cos*14 - distance/160, cos*38):
        probs = logits.softmax(0).cpu().numpy()
        result.append((np.bincount(ids[start+1:], weights=probs, minlength=vocab), bucket, BINS))
    return result
