"""Periodic lexical shrinkage while the LM's input and output matrices are tied."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.distributed as dist

from track_1_short.perf.kernels.cross_entropy import quantize_lm_head_dual


def form(token):
    space = token.startswith(b" ")
    stem = token[1:] if space else token
    if len(stem) < 3 or not stem.isascii() or not stem.isalpha():
        return None
    case = 0 if stem.islower() else 1 if stem.istitle() else 2 if stem.isupper() else 3
    return stem.lower(), 4 * int(space) + case


def fit_sharing(files, rank, device):
    counts = np.zeros(50304, dtype=np.int64)
    for name in files[:4][rank::dist.get_world_size()]:
        path = Path(name)
        if "train" not in path.name or "val" in path.name:
            raise ValueError(path)
        ids = np.fromfile(path, dtype="<u2", count=8_000_000, offset=1024)
        counts += np.bincount(ids, minlength=len(counts))
    freq = torch.from_numpy(counts).to(device)
    dist.all_reduce(freq)
    freq = freq.cpu().numpy() + 3
    groups = defaultdict(list)
    for token, i in tiktoken.get_encoding("gpt2")._mergeable_ranks.items():
        parts = form(token)
        if parts:
            word, style = parts
            groups[word].append((i, style))
    dst, src, tau, styles, src_styles = [], [], [], [], []
    for members in groups.values():
        anchor, anchor_style = max(members, key=lambda pair: (freq[pair[0]], -pair[0]))
        for member, style in members:
            if member == anchor:
                continue
            dst.append(member)
            src.append(anchor)
            tau.append(min(0.27, 0.09 * (freq[anchor] / freq[member])**0.30))
            styles.append(style)
            src_styles.append(anchor_style)
    styles = np.asarray(styles)
    src_styles = np.asarray(src_styles)
    # Use variant/anchor pairs in each form transition to estimate a mean offset on the fly.
    transition = styles * 8 + src_styles
    classes = np.eye(64, dtype=np.float32)[transition].T
    classes /= np.maximum(classes.sum(1,keepdims=True),1)
    put = lambda value,dtype: torch.as_tensor(value,device=device,dtype=dtype)
    return (put(dst,torch.long), put(src,torch.long), put(tau,torch.float32),
            put(transition,torch.long), put(classes,torch.bfloat16))


@torch.no_grad()
def shrink(model, sharing, decay):
    dst, src, rates, transition, class_means = sharing
    w = model.lm_head.weight
    difference = w.T[src] - w.T[dst]
    # Preserve the mean output-head difference for each pair of casing/space forms.
    bias = class_means @ difference.bfloat16()
    update = (difference.float() - bias[transition].float()) * (decay*rates[:,None])
    w.T.index_copy_(0, dst, (w.T[dst].float() + update).to(w.dtype))
    model.embed.weight.copy_(w.T)
    quantize_lm_head_dual(w, model._lm_head_f8_row, model._lm_head_f8_col, model._lm_head_inv_w_s)
