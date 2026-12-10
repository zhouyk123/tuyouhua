"""Batched Muon with axis-wise second moment and separate Q/K/V polar factors."""
from collections import defaultdict
import math
import torch


class NorMuon(torch.optim.Optimizer):
    def __init__(self, matrices, qkv, lr, momentum=.95, beta2=.95):
        super().__init__(matrices, dict(lr=lr, momentum=momentum, beta2=beta2, weight_decay=.025))
        qkv_ids = {id(p) for p in qkv}
        self.buckets = defaultdict(list)
        for p in self.param_groups[0]['params']:
            splits = 3 if id(p) in qkv_ids else 1
            self.buckets[(p.shape[0]//splits, p.shape[1], splits)].append(p)

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        lr, beta, beta2 = group['lr'], group['momentum'], group['beta2']
        for (rows, cols, splits), params in self.buckets.items():
            axis = -1 if rows >= cols else -2
            shape = (splits, rows, 1) if rows >= cols else (splits, 1, cols)
            for p in params:
                if not self.state[p]:
                    self.state[p]['momentum_buffer'] = torch.zeros_like(p)
                    self.state[p]['second_moment'] = p.new_zeros(shape)
            buffers = [self.state[p]['momentum_buffer'] for p in params]
            grads = [p.grad for p in params]
            torch._foreach_lerp_(buffers, grads, 1-beta)
            lookahead = torch._foreach_lerp(grads, buffers, beta)
            x = torch.stack(lookahead).reshape(-1,rows,cols).bfloat16()
            if rows > cols:
                x = x.transpose(1,2)
            x = x / (x.norm(dim=(-2,-1), keepdim=True) + 1e-7)
            for _ in range(5):
                a = x @ x.mT
                poly = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
                x = torch.baddbmm(x, poly, x, beta=3.4445)
            if rows > cols:
                x = x.transpose(1,2)
            u = x.float()
            moments = [self.state[p]['second_moment'] for p in params]
            obs = u.square().mean(axis, keepdim=True).split(splits)
            torch._foreach_lerp_(moments, list(obs), 1-beta2)
            scaled = u * torch.cat(moments).clamp_min(1e-12).rsqrt()
            scaled *= u.norm(dim=(-2,-1), keepdim=True) / scaled.norm(dim=(-2,-1), keepdim=True).clamp_min(1e-8)
            updates = scaled.reshape(len(params), *params[0].shape).unbind()
            torch._foreach_mul_(params, 1-lr*group['weight_decay'])
            torch._foreach_add_(params, list(updates), alpha=-lr*math.sqrt(max(1.,rows/cols)))
