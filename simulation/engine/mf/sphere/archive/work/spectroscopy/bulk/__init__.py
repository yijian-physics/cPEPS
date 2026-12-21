"""Wick ordered physical interaction on the retained angular modes.

Build once with bash bulk/build.sh. A Bulk instance has mutable transform buffers,
so use distinct instances for different threads and initialize them serially.
"""
import numpy as np
import ctypes as ct
from pathlib import Path
from scipy.special import roots_legendre, gammaln, lpmv

def _load():
    p = ct.c_void_p
    i = ct.c_int
    d = ct.c_double
    so = ct.CDLL(str(Path(__file__).with_name('physical.so')))
    so.sph_init.argtypes = [i,i,p,p,d,d,d]
    so.sph_init.restype = p
    so.sph_free.argtypes = [p]
    so.sph_free.restype = None
    so.sph_run.argtypes = [p,i,p,p,p]
    so.sph_run.restype = None
    so.sph_coeff.argtypes=[p,i,p,p]
    so.sph_coeff.restype=None
    return so

class Bulk:
    """C-contiguous inputs of shape (...,(L+1)**2) in the frozen sphere convention."""
    def __init__(self,R,L,r,g=58.0):
        self.R, self.L, self.r, self.g = R,L,r,g = float(R),int(L),float(r),float(g)
        if L<0 or L>80 or R<=0:
            raise ValueError("require 0 <= L <= 80 and R positive")
        self.n=(L+1)**2
        l=np.floor(np.sqrt(np.arange(self.n))).astype(int)
        q=l*(l+1)/R**2
        self.A=1+q/16
        self.F=1/self.A
        self.alpha0=np.sqrt((q+.25)/self.A)
        self.omega=self.alpha0*self.A
        self.area=4*np.pi*R**2
        self.wick=C=float(np.sum(.5*self.F**2/self.alpha0)/self.area)
        self.constant=self.area*(-r*C/2+g*C**2/8)
        self.r_eff=r-g*C/2
        self.width=N=4*(L+1)
        x,w=roots_legendre(2*L+1)
        w=w[:L+1]*(self.area/(2*N))
        # Real harmonics of order m. Factors F are included in the forward and adjoint maps.
        z=np.empty((self.n,L+1))
        for m in range(L+1):
            li=np.arange(m,L+1)
            norm=np.sqrt((2*li+1)*(1+(m>0))/self.area)*np.exp(
                .5*(gammaln(li-m+1)-gammaln(li+m+1)))
            a=(self.F[li**2]*norm)[:,None]*lpmv(m,li[:,None],x[:L+1])
            if m:
                z[li**2+2*m-1]=a
                z[li**2+2*m]=a
            else:
                z[li**2]=a
        self._lib=_load()
        self.obj=self._lib.sph_init(L,N,z.ctypes.data,w.ctypes.data,
                                    self.r_eff,g/6,self.constant)
        if not self.obj: raise RuntimeError("failed to initialize transform")
    def close(self):
        if getattr(self,'obj',None):
            self._lib.sph_free(self.obj)
            self.obj=None
    __del__=close
    def _apply(self,phi,back):
        phi=np.ascontiguousarray(phi,dtype=np.float64)
        if phi.shape[-1]!=self.n or not self.obj: raise ValueError("shape or closed operator")
        v=np.empty(phi.shape[:-1])
        grad=np.empty_like(phi) if back else None
        self._lib.sph_run(self.obj,v.size,phi.ctypes.data,v.ctypes.data,
                          grad.ctypes.data if back else None)
        return (v,grad) if back else v
    def __call__(self,phi): return self._apply(phi,True)
    def energy(self,phi): return self._apply(phi,False)
    def coeff(self,phi):
        """For physical phi[...,0]=t and fixed remaining modes, return coefficients of 1,t,t²,t⁴."""

        x=np.ascontiguousarray(phi,dtype=np.float64)
        if x.shape[-1]!=self.n or not self.obj: raise ValueError("shape or closed operator")
        ret=np.empty(x.shape[:-1]+(4,))
        self._lib.sph_coeff(self.obj,ret.size//4,x.ctypes.data,ret.ctypes.data)
        return ret
