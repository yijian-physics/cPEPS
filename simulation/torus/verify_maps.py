"""Check the selected real vectors against the original full symmetry average.
No symmetry decomposition is used in the check, so contractions are matrix-free.
Usage in a prepared run tree with existing fields and selected maps
    python3 verify_maps.py T20 00 01
"""
import sys, time, numpy as np
import graded as g
lv=g.lv
def check(key):
    t=time.time()
    ts=g.terms[key];p=g.momentum(key)
    lookup={lv.key(z):j for j,z in enumerate(ts)}
    perms=[np.array([lookup[lv.key(v)] for v in lv.transforms(ts,q)]) for q in lv.group if lv.op(q,p)==p]
    with np.load(g.root/'maps'/f'S{key}.npz') as d:
        T=d['T'];E=d['E']
    C=np.diag(E.real)
    for i,x in enumerate(E.imag):
        if x>0:
            assert i+1<len(E) and E[i+1]==np.conj(E[i])
            C[i,i+1]=x;C[i+1,i]=-x
    # In each symmetry component the two matrix-vector products are accumulated
    # before the original permutation average. This uses all original monomials.
    rolled=np.column_stack([T[np.argsort(u)] for u in perms])
    S=np.zeros_like(rolled);H=np.zeros_like(rolled)
    for b in range(0,96,4):
        x,h,w,e=g.data('tr',range(b,b+4))
        v,d=lv.values(x,h,ts)
        R=v.view(float);D=d.view(float)
        F=R.T@rolled
        S+=R@(w.repeat(2)[:,None]*F)
        H+=R@(w.repeat(2)[:,None]*(D.T@rolled+e.repeat(2)[:,None]*F))
        del R,D,v,d,F
    def avg(A):return sum(v[u] for u,v in zip(perms,np.hsplit(A,len(perms))))/len(perms)
    st=avg(S);ht=avg(H)
    error=np.linalg.norm(ht-st@C,axis=0)/(np.linalg.norm(ht,axis=0)+np.linalg.norm(st@C,axis=0))
    print(key,'max residual',error.max(),'time',time.time()-t,flush=True)
    assert max(error)<1e-6
if __name__=='__main__':
    g.initialize(sys.argv[2:])
    for key in sys.argv[2:]:check(key)
