"""From the experiment folder with PYTHONPATH=. and the GPT-2 tokenizer cache."""
import numpy as np
import torch
import infer
from track_1_short.doc_cache import doc_components, EDGES
from track_1_short.token_norm import NORM_MAP
from track_1_short.neighbor_cache import neighbors, prefix_votes
def main():
    rng=np.random.default_rng(289)
    x=rng.choice(np.array([500,123,3430,703,333,42,932,304,4321,22,55,21523,849,1764],dtype=np.int32),4096)
    x[[0,56,512,2200]]=50256
    y=np.roll(x,-1)
    t=torch.tensor(x,device="cuda")
    u=torch.tensor(y,device="cuda")
    first=torch.arange(len(x),device='cuda')==0
    edges=torch.tensor(EDGES,device='cuda')
    norm=NORM_MAP.cuda()
    torch.manual_seed(110)
    h=torch.randn(len(x),512,device='cuda',dtype=torch.bfloat16)
    with torch.no_grad():
        output=doc_components(t,u,first,edges,norm)+neighbors(h,t,u)
        positions=[0,1,31,55,56,57,58,511,512,513,1023,1024,2199,2200,3501,4094]
        for pos in positions:
            tokens=x[:pos+1]
            ref=infer.document_histograms(tokens,50304)+prefix_votes(h[:pos+1],tokens,50304)
            for (q,g,n),(q0,g0,n0) in zip(output,ref,strict=True):
                assert n==n0 and g[pos].item()==g0 and abs(q[pos].item()-q0[y[pos]])<1e-6,(pos,n,g[pos].item(),g0,q[pos].item(),q0[y[pos]])
                assert abs(q0.sum()-int(g0>=0))<1e-6
        # Preserve all positions through 1199 and the target at position 1199.
        t[1201:]=7
        u[1200:]=9
        h[1201:]=0
        after=doc_components(t,u,first,edges,norm)+neighbors(h,t,u)
        for (q,g,n),(q0,g0,n0) in zip(output,after,strict=True):
            assert torch.equal(q[:1200],q0[:1200]) and torch.equal(g[:1200],g0[:1200])
    print(f"{len(output)} experts x {len(positions)} positions and future-suffix checks passed")
if __name__=="__main__":
    main()
