"""Veach and Guibas balance heuristic for the two existing sphere maps.
The alternative density is evaluated at the same field AND final momentum.
"""
import numpy as np
from time import process_time as clock
wide=np.array([1.23,1.12,1.12,1.12]+[1.045]*5)
def inverse_log_ratio(m,x,p,scaled,steps=22,dur=5.):
    """log(free joint Gaussian/q_k) from the inverse. Untouched modes cancel."""
    n=m.flow.n
    a=np.sqrt(2*m.a[:n])
    g=np.ones(n);g[:4]=[1.4,1.13,1.13,1.13]
    z=x[:,:n]*a; p=p.copy()
    ll=np.log(g).sum()-.5*(z*z+p*p).sum(1)
    if scaled:
        z[:,:9]/=wide;ll+=np.log(wide).sum()
    h=dur/steps;c=np.cos(h);s=np.sin(h)
    for j in range(steps,-1,-1):
        t=j/steps
        F=(g**-2-1)*z
        if j:F=(1-t)*F+2*t*m.flow.grad(z/a)/a
        dp=F*(h if 0<j<steps else .5*h)
        length=np.linalg.norm(dp,axis=1)
        if not np.isfinite(length).all():raise FloatingPointError("Nonfinite guide increment")
        limit=np.sqrt(n);idx=length>limit
        if idx.any():dp[idx]*=(limit/length[idx])[:,None]
        p+=dp
        if j:z,p=c*z-s*p,c*p+s*z
    z/=g
    return ll+.5*(z*z+p*p).sum(1)
def forward(m,batch):
    j=20000000+400*10000+batch
    rng=np.random.default_rng(632260300+300*1000+30000+j)
    x,ll,p=m.flow.draw(rng,128,22,5.,return_p=True)
    if j%4:
        ll+=np.log(wide).sum()-(x[:,:9]**2)@((wide*wide-1)*m.a[:9])
        x[:,:9]*=wide
    return x,ll,p
def draw_both(m,batch,test=False):
    t=clock();x,ll,p=forward(m,batch)
    elapsed=clock()-t
    other=inverse_log_ratio(m,x,p,not batch%4)
    l0,l1=(other,ll) if batch%4 else (ll,other)
    mix=-np.logaddexp(np.log(.25)-l0,np.log(.75)-l1)
    overhead=clock()-t-elapsed
    check=0.
    if test:
        import calculate
        u,v=calculate.draw(batch)
        assert np.array_equal(x,u) and np.array_equal(ll,v)
        check=np.abs(inverse_log_ratio(m,x,p,bool(batch%4))-ll).max()
        assert check<1e-8,check
    return x,ll,mix,l0-l1,elapsed,overhead,check
