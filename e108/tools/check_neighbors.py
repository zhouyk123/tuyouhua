import numpy as np,torch
from track_1_short.neighbor_cache import neighbors,prefix_votes
torch.manual_seed(7)
h=torch.randn(2048,512,device='cuda',dtype=torch.bfloat16)
x=torch.randint(0,8,(2048,),device='cuda',dtype=torch.int32)
x[511]=x[600]=x[1130]=50256
y=x.roll(-1).long()
out=neighbors(h,x,y)
for pos in [0,1,2,30,511,512,515,599,600,601,612,1024,1099,1130,1500,2019]:
 ref=prefix_votes(h[:pos+1],x[:pos+1].cpu().numpy(),50304)
 for (p,g,n),(q,b,_n) in zip(out,ref):
  assert int(g[pos])==b and abs(q[y[pos].item()]-p[pos].item())<1e-6 and (b<0 or abs(q.sum()-1)<1e-6), (pos,g[pos],b,q[y[pos].item()],p[pos])
x[350:]=x[350:]+1
h[350:]=-h[350:]
out2=neighbors(h,x,y)
for a,b in zip(out,out2):
 for ai,bi in zip(a[:2],b[:2]):
  assert torch.equal(ai[:350],bi[:350])
print('two expert prefix probability, mass, group and future perturbation checks passed')
