"""Record-index jumps (note, Lemma ``lem:height-jumps``): H <= K (1 + Lambda + 2J), where J is the
total upward movement of the record base index. Measures J against Lambda on free walks, and checks
the inequality on confined walks and on the ring walk of ``exp_loop_height_ring.py``.

Usage: ``uv run python -u exp_loop_height_jumps.py``
"""
import numpy as np
from collections import Counter
S8=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
def run(seq):
    best={}; path=[(0,0)]; pos={(0,0):0}; v=Counter({(0,0):1}); lam=H=0; idx=[]
    for y in seq:
        v[y]+=1
        if y in pos:
            i=pos[y]; h=1+max(best.get(z,0) for z in path[i:])
            if h>H: H=h; idx.append(i)
            for z in path[i:]: best[z]=h
            for z in path[i+1:]: del pos[z]
            del path[i+1:]
        else:
            pos[y]=len(path); path.append(y)
        lam=max(lam,len(path)-1)
    d=np.diff(idx); J=int(d[d>0].sum()); nB=int((d>0).sum()); nA=int((d<0).sum())
    return H,lam,max(v.values()),J,nB,nA
def free(T,rng):
    x=(0,0); out=[]
    for k in rng.integers(0,8,T): x=(x[0]+S8[k][0],x[1]+S8[k][1]); out.append(x)
    return out
rng=np.random.default_rng(41)
print("T\tE H\tE Lam\tE J\tE J/Lam\tE #B\tE #A\tE meanBjump\tmax H/(K(1+Lam+2J))")
for T,n in ((10**3,200),(10**4,100),(10**5,30),(10**6,6)):
    r=np.array([run(free(T,rng)) for _ in range(n)],float)
    H,lam,K,J,nB,nA=r.T
    print(T, f"{H.mean():.0f}", f"{lam.mean():.0f}", f"{J.mean():.0f}", f"{(J/lam).mean():.2f}", f"{nB.mean():.0f}", f"{nA.mean():.0f}",
          f"{(J/np.maximum(nB,1)).mean():.2f}", f"{(H/(K*(1+lam+2*J))).max():.3f}", sep="\t", flush=True)

S4=[(0,1),(0,-1),(1,0),(-1,0)]
def boxed(T,R,steps,rng):
    x=(0,0); out=[]
    for _ in range(T):
        while True:
            dx,dy=steps[rng.integers(0,len(steps))]; y=(x[0]+dx,x[1]+dy)
            if max(abs(y[0]),abs(y[1]))<=R: break
        out.append(y); x=y
    return out
from exp_loop_height_ring import ring_walk
w=0
for t in range(100000):
    s=boxed(int(rng.integers(5,300)),int(rng.integers(1,6)),S8 if t%2 else S4,rng)
    H,lam,K,J,nB,nA=run(s)
    if H: w=max(w,H/(K*(1+lam+2*J)))
H,lam,K,J,nB,nA=run(ring_walk(50,3))
print("adversarial max ratio:",w,"; ring:",H,lam,K,J,H/(K*(1+lam+2*J)))
