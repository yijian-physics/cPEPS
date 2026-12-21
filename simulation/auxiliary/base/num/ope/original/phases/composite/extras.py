"""Ten exact nonzero-mean-coordinate Stein fields for the composite powers.

For a retained nonzero physical mean mu_i, multiply v_i by
mu_i+(h_i+h'_i)/(2 alpha_i) and subtract sum_i kvar_i d_i v_i.
The four even-degree vector fields need an odd zero-mode multiplier.
See extras_check.py for independent derivative and integral tests.
"""
from __future__ import annotations
import numpy as np

ODD = [3,4,5,6]
NAMES = ["quartic_0","quartic_1","quartic_2",
         "cubic_1_shell","cubic_1_product","cubic_2_shell","cubic_2_product",
         "quartic_0_low","quartic_1_low","quartic_2_low"]


class _Fields:
    odd=ODD
    names=NAMES

    def __init__(self,K):
        from composite_shell import product_weights
        m=K.m
        if m.L<4 or not hasattr(K,'sf'):
            raise ValueError("Requires full harmonics through at least l=4 and separable field transform")
        self.sf=K.sf
        self.low=(m.ell>0)&(m.ell<=3)
        self.F=m.F.copy()
        self.F[0]=0.
        self.area=m.area
        self.Y=m.Y[:9]
        self.w=m.w
        # k is the variance of the nonzero filtered conditional MEAN under
        # the base Gaussian, distinct from the physical conditional covariance.
        k=K.kvar*self.F**2
        at=np.arange(m.L+1)**2
        if not np.allclose(k,k[at][m.ell],atol=2e-14,rtol=2e-14):
            raise ValueError("The trace formula requires isotropy")
        # For b_l = projection_l(f^2), div grad |b_l|^2/[4(2l+1)]
        # is twice the shell of k*G plus the zero-shell trace term.
        columns=[]
        for mask in [m.ell>0,self.low]:
            kb=k*mask
            coef=product_weights(np.r_[kb[at],0.,0.],m.L,m.area)
            coef=2*coef[:,m.ell]/(2*m.ell+1)
            coef[0]+=kb.sum()/m.area
            columns.extend(coef)
        self._trace=np.ascontiguousarray(np.stack(columns,axis=1))

    def fields(self,base):
        """Return v[batch,10,N] and weighted divergence[batch,10]."""
        mu,b=base[2],base[5]
        if mu.ndim!=2 or mu.shape!=b.shape or mu.shape[1]!=len(self.F) or np.any(mu[:,0]):
            raise ValueError("Expected zeroed mean and projected square")
        a=mu*self.F
        n,N=mu.shape
        v=np.zeros((n,10,N))
        dv=np.zeros((n,10))
        f=self.sf.to_grid(a)*self.w
        v[:,0]=(a*self.F)*(b[:,0,None]/np.sqrt(self.area))
        for ell in (1,2):
            sl=slice(ell**2,(ell+1)**2)
            deg=2*ell+1
            # First quartic, then the two parts of d(a_l.b_l)/d mu.
            v[:,ell]=self.sf.from_grid(f*(b[:,sl]@self.Y[sl]))*(self.F/deg)
            i=3+2*(ell-1)
            v[:,i,sl]=b[:,sl]*(self.F[sl]/deg)
            v[:,i+1]=self.sf.from_grid(f*(a[:,sl]@self.Y[sl]))*(2*self.F/deg)
        # Both cubic terms separately have zero trace by shell completeness
        # and vanishing monopoles. The low projection acts on the field index.
        v[:,7:]=v[:,:3]*self.low
        tr=(a*a)@self._trace
        dv[:,:3],dv[:,7:]=tr[:,:3],tr[:,3:]
        return v,dv


def make(K):
    return _Fields(K)
