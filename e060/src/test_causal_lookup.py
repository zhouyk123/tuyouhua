import sys, ctypes as C
from pathlib import Path
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
import retrieval as r
import numpy as np
lib=r.library()
seq=np.arange(1,170,dtype=np.uint16)
seq[70]=50256
alt=seq.copy()
alt[33]=511
index=object.__new__(r.ContextIndex)
index.lib=lib;index.bits=12;index.shards=2;index.threads=1
rows=[np.zeros(1<<12,np.uint64) for _ in range(2)]
for x,table in zip((seq,alt),rows):lib.build(x.ctypes.data,len(x),table.ctypes.data,12)
group=np.zeros((1<<12,8),np.uint64)
lib.pack(group.ctypes.data,(r.PTR*2)(*[a.ctypes.data for a in rows]),2,12)
index.cp=(r.PTR*2)(seq.ctypes.data,alt.ctypes.data);index.tp=(r.PTR*1)(group.ctypes.data)
index.sizes=np.array([len(seq),len(seq)],np.uint32)
ids,counts,gate,l=index.predict(seq[:100])
assert set(ids[32,counts[32]>0])=={34,511}
assert counts[32,:2].tolist()==[1,1]
assert gate[70:75].max()==0 and l[32]==33
other=seq[:100].copy();other[41:61]=69
for a,b in zip(index.predict(other), (ids,counts,gate,l)):np.testing.assert_array_equal(a[:41],b[:41])
arr=np.resize(seq[:50],2100)
assert index.predict(arr)[3][2048:2052].sum()==0
print('e058 native CPU test passed; multiple successors, exact suffix, EOS, original row boundary, future independence.')
