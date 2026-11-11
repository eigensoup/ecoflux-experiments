"""Counterexample to H <= K Lambda (note, Proposition ``prop:ring``): rotate the record around the
eight neighbours of the origin. Phase j steps to RING[j], bounces m times to RING[j-1] (which
carries the maximal value), and steps back to the origin; Lambda = 2 throughout.

Usage: ``uv run python exp_loop_height_ring.py``
"""
from collections import Counter
RING=[(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]
def stats(seq):
    best={}; path=[(0,0)]; pos={(0,0):0}; v=Counter({(0,0):1}); lam=H=0
    for y in seq:
        v[y]+=1
        if y in pos:
            i=pos[y]; h=1+max(best.get(z,0) for z in path[i:]); H=max(H,h)
            for z in path[i:]: best[z]=h
            for z in path[i+1:]: del pos[z]
            del path[i+1:]
        else:
            pos[y]=len(path); path.append(y)
        lam=max(lam,len(path)-1)
    return H,lam,max(v.values())
def ring_walk(m,laps):
    seq=[]
    for lap in range(laps):
        for j in range(8):
            x=RING[j]; w=RING[j-1]
            seq.append(x)
            for _ in range(m): seq+= [w,x]
            seq.append((0,0))
    return seq
if __name__ == "__main__":
    for m,laps in ((5,1),(10,1),(10,3),(50,2),(200,5)):
        s=ring_walk(m,laps)
        for a,b in zip([(0,0)]+s,s): assert max(abs(a[0]-b[0]),abs(a[1]-b[1]))==1
        H,lam,K=stats(s); print(f"m={m} laps={laps}: H={H} Lambda={lam} K={K}  H/(K*Lambda)={H/(K*lam):.2f}  H/(K*(Lambda+1))={H/(K*(lam+1)):.2f}")
