import os,sys,numpy as np, time, json, functools
from pathlib import Path
from multiprocessing import Pool
here=Path(__file__).resolve().parent
out=here/'results';cache=here/'cache'
arch=here.parent/'archive'
sys.path.insert(0,str(arch/'run/src'))
args=sys.argv
sys.argv=['','S','300']
import spectral as spec
sys.argv=args
from sampling import Fast,Vacuum,ct,grid,repeat,legvander,roots_legendre
from extend import Extended
@functools.lru_cache(None)
def vac():return spec.tuned()
def load(j):return dict(np.load(cache/f'r{j}.npz'))
def parallel(f,jobs,n=7):
 t=time.time()
 with Pool(n) as p:
  for i,q in enumerate(p.imap_unordered(f,jobs)):
   if i==0 or (i+1)%8==0 or i+1==len(jobs):print(f.__name__,i+1,q,round(time.time()-t,2),flush=True)
def gen(j):
 f=cache/f'r{j}.npz'
 if f.exists():return
 v=vac();m=v.m
 r=spec.data(30000+j,v)
 w=r['w'];w=w/w.sum()
 np.savez(f,**r)
 return j,round(w@r['e'],6),round(1/(w@w),1)
if __name__=='__main__':
 v=vac();print('r',v.m.r+v.dm,'mass',v.mass+v.dm,len(v.b),flush=True)
 parallel(gen,range(*map(int,sys.argv[1:])),8)

from scipy import linalg as la
from amplitude import Plan
from sampling import lib as fuse
from vacuum import Proposal
import csv
def shell(m):
    l=np.arange(m.L+1)
    return l,m.w[l*l]-.5,m.b.F[l*l]
def dataset(prefix,ij):
 arr=[dict(np.load(cache/f'{prefix}{i}.npz')) for i in ij]
 return {k:np.concatenate([a[k] for a in arr]) for k in arr[0]}
def table(f,rows):
 with open(f,'w',newline='') as w:
  c=csv.DictWriter(w,list(rows[0]));c.writeheader();c.writerows(rows)
def wavenumber2(u,e,hi,trunc):return int(min(hi,np.searchsorted(u*e,trunc,side='right')-1))

def qmat(nq, poly='inv', m=None):
    """Orthogonal basis of A^{-2} x^k for k=1,...,nq and x=mu/Omega."""
    assert poly == 'inv'
    if m is None:
        m = vac().m
    ell, e, F = shell(m)
    z = .5/(e+.5)
    V = np.polynomial.chebyshev.chebvander(2*z-1,nq-1) * ((F**2*z)[:,None])
    return np.linalg.qr(V)[0]
