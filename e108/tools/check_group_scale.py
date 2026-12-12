"""Check local half-scaling vs. four-card full-scale reduction on synthetic groups."""
import torch
from track_1_short.perf.kernels.row_scatter import scatter_add_rows

torch.manual_seed(10345)
for dtype in (torch.bfloat16,torch.float32):
    grads=torch.randn((8192,512),device='cuda',dtype=dtype)
    indices=torch.randperm(len(grads),device='cuda').int()
    old=torch.zeros_like(grads)
    new=torch.zeros_like(old)
    scatter_add_rows(grads*0.5,indices,old)
    scatter_add_rows(grads,indices,new,halve=True)
    assert torch.equal(new,old)
    unscaled=torch.zeros_like(old)
    scatter_add_rows(grads,indices,unscaled)
    assert torch.equal(unscaled,old*2)
    acc=torch.randn_like(grads)
    expect=acc+(grads*.5)
    torch._foreach_add_([acc],[grads],alpha=.5)
    assert torch.equal(acc,expect)
    print(dtype, 'dense accumulation and sparse scatter matched exactly')
