"""Print which routes really differ when partners are redrawn within the regions."""
import numpy as np
from core.connectivity import build_connectivity, LINKS
b=build_connectivity(512); h=b.half_size
def key(c):
    o=np.lexsort((c.source,c.target)); return c.source[o],c.sign[o],np.nan_to_num(c.initial[o],nan=9)
k=key(b); full=b.shuffled(6,within_regions=True); n=0
for l in LINKS:
    c=b.shuffled(6,within_regions=True,only=(l.source,l.target)); q=key(c)
    d=sum((x!=y) for x,y in zip(k,q))>0; n+=(c.source!=b.source).sum()
    assert len(np.unique(c.target*2*h+c.source))==len(c.source)
    print(f'{l.source}>{l.target}: real change in {int(d.sum())} of {((c.source!=b.source)).sum()} moved')
print('all routes together = full inside shuffle:', n==(full.source!=b.source).sum())
