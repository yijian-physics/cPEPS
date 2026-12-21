"""Conditional connected Phi² shell insertions for a sphere estimator.Kernel.

Only prepare() is needed in the contraction loop. The zero-mode disconnected
part must be subtracted AFTER pooling and solving for the source, in every
replica. Rebuild the observer if the Gaussian kernel or cutoff changes.
"""
from __future__ import annotations
import numpy as np

NAMES = ("composite_reduced_mean_00", "composite_reduced_power_l0",
         "composite_reduced_power_l1", "composite_reduced_power_l2")


class _Observer:
    def __init__(self, K):
        # estimator imports the archive's physical engine. Reuse the checked
        # Gaussian completion verbatim, including its positive-rational tail.
        from composite_shell import conditional_covariance_completion, product_weights
        m=K.m
        if m.L<2 or m.n!=(m.L+1)**2 or not np.array_equal(m.ell,np.repeat(
                np.arange(m.L+1),2*np.arange(m.L+1)+1)):
            raise ValueError("Expected complete real harmonic shells through at least L=2")
        if m.F[0]!=1. or not np.allclose(m.F,m.Ft[m.ell],atol=2e-14,rtol=2e-14):
            raise ValueError("Expected the physical Phi=A^-1 phi filter")
        k,kk,meta=conditional_covariance_completion(m,K.a)
        weights=product_weights(k,m.L,m.area)
        # kg_l = sum_j weights_lj * sum_m a_jm^2/(2j+1).
        # Fuse filter, shell normalization and 4 into a single GEMM.
        self._kg4=np.ascontiguousarray((weights[:,m.ell]*
                        (4*m.F**2/(2*m.ell+1))).T)
        self._kg4_zero=4*weights[:,0]
        self._kk2=2*kk
        self._F=m.F[:9].copy()
        self._inv_area=1./m.area
        self._inv_sqrt_area=1./np.sqrt(m.area)
        self.metadata=dict(meta, names=list(NAMES),
             polynomial_variable="physical phi00", powers=[0,1,2,3,4],
             normalization="divide each pooled contraction by the same pooled overlap",
             ensemble_connected="subtract normalized mean00 squared from normalized P0",
             preparation="uses cached nonzero mu and projected square of filtered mean")

    def prepare(self,base):
        """Return (batch,4,5) ascending physical-x coefficients, x=phi00.

        If X[b,k,i,j] is the integrated, importance-weighted source matrix
        for x**k, the insertions are einsum('bok,bkij->boij', coeffs, X).
        The k=1 term matters for the two nonzero powers. The k=3 term is zero.
        """
        mu,b=base[2],base[5]
        if mu.ndim!=2 or mu.shape!=b.shape or mu.shape[1]!=len(self._kg4) or np.any(mu[:,0]):
            raise ValueError("Expected zeroed mu[:,0] and its projected filtered square")
        y=np.zeros((len(mu),4,5),dtype=np.float64)
        ar,s=self._inv_area,self._inv_sqrt_area
        y[:,0,0]=b[:,0]
        y[:,0,2]=s
        y[:,1:,0]=(mu*mu)@self._kg4+self._kk2
        y[:,1:,2]=self._kg4_zero
        y[:,1,0]+=b[:,0]**2
        y[:,1,2]+=2*s*b[:,0]
        y[:,1,4]=ar
        for ell in (1,2):
            q=slice(ell*ell,(ell+1)**2)
            a=mu[:,q]*self._F[q]
            v=b[:,q]
            n=2*ell+1
            y[:,ell+1,0]+=np.einsum("bi,bi->b",v,v)/n
            y[:,ell+1,1]=np.einsum("bi,bi->b",v,a)*(4*s/n)
            y[:,ell+1,2]+=np.einsum("bi,bi->b",a,a)*(4*ar/n)
        return y


def make(K):
    """Bind geometry once. Shared across quartic proposals at fixed geometry."""
    return _Observer(K)


def connected(normalized, metadata):
    """Apply to pooled normalized [...,4] moments, also inside each refit.

    A positive central denominator alone is insufficient for inference. Require
    a statistically resolved lower endpoint above the deterministic tail bound.
    """
    values=np.asarray(normalized,dtype=float)
    if values.shape[-1]!=4 or not np.all(np.isfinite(values)):
        raise ValueError("Four finite normalized composite moments required")
    p=values[...,1:].copy()
    p[...,0]-=values[...,0]**2
    d=p[...,:-1]-p[...,1:]
    bound=metadata["composite_D_absolute_tail_bound"]
    if np.any(d[...,0]<=bound):
        raise ValueError("Composite denominator not positive above Gaussian tail bound")
    return p,d,d[...,1]/d[...,0]
