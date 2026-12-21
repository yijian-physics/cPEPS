import sys,time,os,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'sphere/resolvent'))
sys.path.insert(0,str(here/'sphere/archive/work/spectroscopy'))
from extend import *
from types import SimpleNamespace
class Proposal:
 def __init__(self,v,L=None):
    m=v.m;self.m=m
    a=np.load(root/'inputs'/f'base{m.id}_1.npz')['b']
    L=round(5*m.R) if L is None else L
    self.n=(L+1)**2
    self.q=2*a[m.l[:self.n]]
    self.terms=[]
    for t,l,u in zip([.015,.09,.28,.75],[L,L,round(3*m.R),round(2.3*m.R)],a[-4:]):
        l=min(l,L);n=(l+1)**2
        op=Bulk(m.R,l,0,24);f=np.exp(-t*(m.w[:n]-.5))
        c=np.sum(.5*(f*op.F)**2/m.a[:n])/m.area
        self.q[:n]+=12*u*(op.wick-c)*(op.F*f)**2
        self.terms.append((op,n,f,f*u))
 def grad(self,x):
    g=x*self.q
    for op,n,f,u in self.terms:g[:,:n]+=op(x[:,:n]*f)[1]*u
    return g
 def draw(self,rng,B,steps=12,dur=2.7,g0=1.4,g1=1.13,return_p=False):
    m=self.m;n=self.n
    a=np.sqrt(2*m.a[:n])
    g=np.ones(n);g[:4]=[g0,g1,g1,g1]
    X=m.draw(rng,B)
    z=X[:,:n]*a;p=rng.normal(size=z.shape)
    ll=np.sum(np.log(g))+.5*(z*z+p*p).sum(1)
    z*=g
    # Anneal from the inflated Gaussian to the nonlinear four-filter guide.
    # Each kick and rotation preserves the joint dX dp volume.
    h=dur/steps;c=np.cos(h);s=np.sin(h)
    for j in range(steps+1):
        t=j/steps
        if j==0:F=(g**-2-1)*z
        else:F=(1-t)*(g**-2-1)*z+2*t*self.grad(z/a)/a
        # Bound the increment in whitened coordinates, once per combined kick.
        dp=F*(h if 0<j<steps else .5*h)
        length=np.linalg.norm(dp,axis=1)
        if not np.isfinite(length).all():raise FloatingPointError("Nonfinite guide increment")
        limit=np.sqrt(n)
        idx=length>limit
        if idx.any():dp[idx]*=(limit/length[idx])[:,None]
        p-=dp
        if j<steps:z,p=c*z+s*p,c*p-s*z
    X[:,:n]=z/a
    ll-=.5*(z*z+p*p).sum(1)
    if return_p:return X,ll,p
    return X,ll
def source(j,m):
 from types import SimpleNamespace
 if not hasattr(m,'flow'):m.flow=Proposal(SimpleNamespace(m=m))
 rng=np.random.default_rng(632260300+300*1000+30000+j)
 x,ll=m.flow.draw(rng,128,22,5.)
 if j%4:
   g=np.array([1.23,1.12,1.12,1.12]+[1.045]*5)
   ll+=np.log(g).sum()-(x[:,:9]**2)@((g*g-1)*m.a[:9]);x[:,:9]*=g
 return x,ll
def shell(m):
    l=np.arange(m.L+1)
    return l,m.w[l*l]-.5,m.b.F[l*l]
def wavenumber2(u,e,hi,trunc):return int(min(hi,np.searchsorted(u*e,trunc,side='right')-1))

def feat(x,d,n=8,cut=21):
 # F= (d*mu/L)^k V_d and derivatives
 b=len(x)
 if d==2:
  j=np.arange(73)**2
  c=(m.b.F[j]**2)[:,None]*(.5/m.w[j,None])**np.arange(1,n+1)
  q=np.add.reduceat(x*x,j,axis=1)-(2*np.arange(73)+1)*.5/m.a[j]
  return q@c,(-2*m.w[j]*q)@c,2*x[:,:,None]*(c[m.l]*np.sqrt(m.A[:,None]))
