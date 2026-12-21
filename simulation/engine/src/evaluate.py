from irreps import Plan
import numpy as np,ctypes as ct
from pathlib import Path
lib=ct.CDLL(str(Path(__file__).resolve().parent/'poly.so'))
lib.eval.argtypes=[ct.c_int]*6+[ct.c_void_p]*11
lib.eval.restype=None
ell=np.sqrt(np.arange(169)).astype(int);q=ell*(ell+1)/9;A=1+q/16
sd=np.sqrt(.5*A/np.sqrt(A*(q+.25)))
lap=A/sd**2
def vals(p,x,h,e):
 n=len(x);m=2*p.J+1
 assert n%8==0 and x.shape[1]>=169 and h.shape[1]>=169
 P=np.empty((m*n,p.n));T=np.empty_like(P)
 fields=p.args+[np.ascontiguousarray(x[:,:169]/sd),np.ascontiguousarray(h[:,:169]/sd),lap,np.ascontiguousarray(e),P,T]
 lib.eval(n,169,len(p.mon),len(p.ptr)-1,m,p.n,*[a.ctypes.data for a in fields])
 return P,T
def loadfields(lab,i,n):
 a=[dict(np.load(f'data/{lab}{k}.npz')) for k in range(i,i+n)]
 return {k:np.concatenate([d[k] for d in a]) for k in a[0]}
