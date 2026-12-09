from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Config:
    vocab: int = 50257
    eos: int = 50256
    width: int = 1024
    heads: int = 8
    layers: int = 12
    ff: int = 2816
    rows: int = 262144
    mem: int = 256
    memory_layers: tuple = (0, 6)


def indices(ids, eos, rows):
    # Zero indexes missing history; ordinary token IDs are shifted by one.
    cur = ids + 1
    prev = F.pad(cur, (1, 0))[:, :-1]
    prev2 = F.pad(prev, (1, 0))[:, :-1]
    valid2 = (prev != 0) & (prev != eos + 1) & (ids != eos)
    valid3 = valid2 & (prev2 != 0) & (prev2 != eos + 1)
    bi = cur * 104729 + prev * 130363
    tri = bi * 65537 + prev2 * 8191
    return (bi % rows, valid2), (tri % rows, valid3)


class Memory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tables = nn.ModuleList([nn.Embedding(cfg.rows, cfg.mem) for _ in range(2)])
        self.proj = nn.Linear(2 * cfg.mem, cfg.width, bias=False)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x, keys):
        features = [table(k) * valid.unsqueeze(-1) for table, (k, valid) in zip(self.tables, keys)]
        return x + self.gate.sigmoid() * self.proj(torch.cat(features, dim=-1))


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.norm1 = nn.RMSNorm(c.width, eps=1e-6)
        self.norm2 = nn.RMSNorm(c.width, eps=1e-6)
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)
        self.gate_up = nn.Linear(c.width, 2 * c.ff, bias=False)
        self.down = nn.Linear(c.ff, c.width, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        y = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        gate, up = self.gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class ShallowLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.checkpoint_head = True
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.memory = nn.ModuleDict({str(i): Memory(c) for i in c.memory_layers})
        self.norm = nn.RMSNorm(c.width, eps=1e-6)
        self.head = nn.Linear(c.width, c.vocab, bias=False)
        h = c.width // c.heads
        freq = 10000 ** (-torch.arange(0, h, 2, dtype=torch.float32) / h)
        angles = torch.outer(torch.arange(2048), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for p in self.parameters():
            if p.ndim == 2:
                nn.init.normal_(p, std=0.02)

    def summed_loss(self, hidden, targets):
        return F.cross_entropy(self.head(hidden).float(), targets, reduction="sum")

    def forward(self, ids, targets=None, chunk=4096):
        keys = indices(ids, self.cfg.eos, self.cfg.rows)
        x = self.embed(ids)
        if ids.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))
        cos, sin = self.cos[:ids.size(1)], self.sin[:ids.size(1)]
        for i, block in enumerate(self.blocks):
            if str(i) in self.memory:
                x = self.memory[str(i)](x, keys)
            x = block(x, cos, sin)
        x = self.norm(x)
        if targets is None:
            return self.head(x)
        hidden = x.flatten(0, 1)
        parts = []
        for h, t in zip(hidden.split(chunk), targets.reshape(-1).split(chunk)):
            if torch.is_grad_enabled() and self.checkpoint_head:
                parts.append(checkpoint(self.summed_loss, h, t, use_reentrant=False))
            else:
                parts.append(self.summed_loss(h, t))
        return torch.stack(parts).sum() / targets.numel()
