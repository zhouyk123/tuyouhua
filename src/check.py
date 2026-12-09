from io import BytesIO
from tempfile import TemporaryDirectory
from pathlib import Path
import argparse
import numpy as np
import torch.distributed as dist
from bench import DistributedMuon, validate
import torch
from torch.nn import functional as F
from model import Config, ShallowLM, indices


def main():
    torch.manual_seed(42)
    with torch.device("meta"):
        full = ShallowLM(Config())
    count = sum(p.numel() for p in full.parameters())
    assert 500_000_000 < count < 2_000_000_000
    c = Config(vocab=31, eos=30, width=32, heads=4, layers=3, ff=48,
               rows=97, mem=8, memory_layers=(0, 2))
    model = ShallowLM(c)
    ids = torch.tensor([[2, 3, 4, 30, 5, 6, 7]])
    keys = indices(ids, c.eos, c.rows)
    assert keys[0][1].tolist() == [[False,True,True,False,False,True,True]]
    assert keys[1][1].tolist() == [[False,False,True,False,False,False,True]]
    changed = ids.clone()
    changed[:, 5:] = 9
    torch.testing.assert_close(model(ids)[:, :5], model(changed)[:, :5])
    y = torch.roll(ids, -1, 1)
    ref = F.cross_entropy(model(ids).flatten(0,1), y.flatten())
    ref.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    actual = model(ids, y, chunk=3)
    actual.backward()
    torch.testing.assert_close(actual, ref)
    for p, g in zip(model.parameters(), grads):
        torch.testing.assert_close(p.grad, g)
    assert all(t.weight.grad.abs().sum() > 0 for mem in model.memory.values() for t in mem.tables)
    buf = BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    clone = ShallowLM(c)
    clone.load_state_dict(torch.load(buf, weights_only=True))
    torch.testing.assert_close(model(ids), clone(ids))
    with TemporaryDirectory() as folder:
        dist.init_process_group("gloo", init_method=(Path(folder)/"init").as_uri(), rank=0, world_size=1)
        val = np.array([1,2,3,4,30,5,6,7,8,9,4,3,2,1,7], dtype=np.uint16)
        val_x = torch.tensor(val[:-1].astype(np.int64)).reshape(2,7)
        val_y = torch.tensor(val[1:].astype(np.int64)).reshape(2,7)
        exact = F.cross_entropy(model(val_x).flatten(0,1), val_y.flatten()).item()
        got = validate(model, val, 0, torch.device("cpu"), total=14, sequences=1, length=7)
        assert abs(got-exact) < 1e-5
        before = model.blocks[0].out.weight.detach().clone()
        DistributedMuon(model,0,1).step(0.02)
        after = model.blocks[0].out.weight
        assert torch.isfinite(after).all() and not torch.equal(after,before)
        dist.destroy_process_group()
    assert 10420224 // (4*2048) == 1272 and 1272 % 24 == 0
    print(f"Full parameters {count}; tiny model causality, EOS memory reset, loss, gradients and reload passed")


def four_rank_check():
    """Check shard ownership and validation offsets with four CPU ranks."""
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    torch.manual_seed(42)
    c = Config(vocab=31, eos=30, width=16, heads=2, layers=4, ff=24,
               rows=31, mem=4, memory_layers=(0,2))
    model = ShallowLM(c)
    # Distinct gradients for each layer catch permutations of exchanged updates.
    for block in model.blocks:
        for p in block.parameters():
            if p.ndim == 2:
                p.grad = torch.randn_like(p)
    from copy import deepcopy
    ref = deepcopy(model)
    matrices = [(a,b) for a,b in zip(model.parameters(),ref.parameters()) if a.grad is not None]
    for a,b in matrices:
        b.grad = a.grad.clone()
    # The same batched polar calculation over all matrices on one CPU rank.
    from unittest.mock import patch
    with patch.object(dist,"all_gather_into_tensor",side_effect=lambda dst,src:dst.copy_(src)):
        DistributedMuon(ref,0,1).step(0.02)
    DistributedMuon(model,rank,4).step(0.02)
    for a,b in matrices:
        torch.testing.assert_close(a,b,rtol=0,atol=1e-5)
    val = (np.arange(57,dtype=np.uint16)*7)%31
    value = validate(model,val,rank,torch.device("cpu"),total=56,sequences=1,length=7)
    x = torch.from_numpy(val[:-1].astype(np.int64)).reshape(8,7)
    y = torch.from_numpy(val[1:].astype(np.int64))
    direct = F.cross_entropy(model(x).reshape(-1,31),y).item()
    assert abs(direct-value)<1e-5
    if rank == 0:
        print("Four-rank Muon matches replicated updates; distributed validation matches direct loss")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--four-rank", action="store_true")
    if parser.parse_args().four_rank:
        four_rank_check()
    else:
        main()
