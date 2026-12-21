"""Global Wick projection, free-energy inversion and conversion to products of local Wick powers."""
import numpy as np, math
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander
from pathlib import Path
import perturb as pt
here=Path(__file__).resolve().parent
def evaluate(m,theta,n=21,cut=21,edges=(.0013,10.5),tol=2e-8):
 l,w0,F=pt.shell(m);w=w0+.5;A=1/F;area=m.area;alpha=w*F;L=m.L
 ts=np.geomspace(*edges,n)
 f=F[:,None]*np.exp(-w0[:,None]*ts)
 f[ts*w0[:,None]>cut]=0.
 # Use the same filters for every power. C_1 is the first filtered mode.
 energies={};P={};b={};pin={}
 for p in range(2,6):
  e=energies[p]=np.geomspace(.5*p,w[-1]*p,135)
  b[p]=np.exp(-np.outer(e-p*.5,ts))
  pin[p]=np.linalg.pinv(b[p]*e[:,None],rcond=tol)*e[None,:]
 # Legendre projections on full sphere. A product of the kernels has finite angular degree.
 nodes,weight=roots_legendre(5*L+3)
 pol=legvander(nodes,5*L)
 plan=pol*((2*np.arange(5*L+1)+1)/area);adj=(pol*(weight*area*.5)[:,None]).T
 def grid(a):
  return (plan[:,:len(a)]@a.reshape(len(a),-1)).reshape(-1,n,n)
 def project(x,r):return (adj[:r]@x.reshape(len(x),-1)).reshape(r,n,n)
 Q=grid(f[:,:,None]*f[:,None,:]*(.5/alpha)[:,None,None])
 H=grid(f[:,:,None]*f[:,None,:]*A[:,None,None])
 def add(T,p,q,v):
  if (p,q) not in T:T[p,q]=np.zeros((q*L+1,n,n))
  T[p,q][:len(v)]+=v
 def product(src,sign):
  # sign +1 separates pairs into global Wick degree; -1 reverses that operation
  T={}
  for (p,q),v in src.items():
   add(T,p,q,v)
   if q==0:continue
   h=grid(v)
   for s in range(1,q+1):
    h=h*(sign*(p-s+1)*(q-s+1)/s)*Q
    add(T,p-s,q-s,project(h,(q-s)*L+1))
  return T
 def deriv(th):
  D={}
  for p in [1,3,5]:
   a=th[(p-1)//2]
   if not np.any(a):continue
   r=lambda y:np.polynomial.polynomial.polyval((p+1)*.5/y,np.r_[0.,a])*(p+1)
   if p==1:
    v=np.zeros_like(f);v[:,0]=r(2*w)*F**2/f[:,0]
   else:v=F[:,None]*r(energies[p]+w[:,None])@pin[p].T
   D[p]=v
  S={}
  for p,v in D.items():
   for q,u in D.items():
    if p>=q:add(S,p,q,(-.5 if p==q else -1.)*A[:,None,None]*v[:,:,None]*u[:,None,:])
  return S
 def invert(S):
  T={}
  for (p,q),z in S.items():
   if p==0:continue
   if q>=2:
    val=b[p]@z@b[q].T
    v=pin[p]@(val/(energies[p][:,None]+energies[q]))@pin[q].T
    if p==q:v=.5*(v+v.swapaxes(-1,-2))
   elif q==1:
    v=np.zeros_like(z)
    if p==1:v[:,0,0]=np.einsum('iab,ia,ib->i',z,f,f)/(2*w*f[:,0]**2)
    else:v[:,:,0]=((np.einsum('iab,ib->ia',z,f)@b[p].T)/(energies[p]+w[:,None]))@pin[p].T/f[:,0,None]
   else:
    v=np.zeros_like(z)
    v[0,:,0]=pin[p]@((b[p]@z[0].sum(1))/energies[p])
   T[p,q]=v
  return T
 def pack(T):
  # Matrix elements between the local powers. C0=sqrt(area); C1=f_0*x, C2,...,C5 use n scales.
  U={}
  for (p,q),v in T.items():
   if p==0:c=v.sum(2,keepdims=True).sum(1,keepdims=True)
   elif q==0:c=v.sum(2,keepdims=True)
   elif q==1:
    c=(v@f[:,:,None])/f[:,0,None,None]
    if p==1:c=(f[:,None,:]@c)/f[:,0,None,None]
   else:c=v
   U[p,q]=c
  return U
 def solution(T):
  K=product(invert(T),-1)
  J={}
  for (p,q),v in K.items():
   if q>0:add(J,p-1,q-1,p*q*project(grid(v)*H,(q-1)*L+1))
  return (pack(K),pack(J),pack(product(T,-1)))
 th=np.zeros((3,4));th[0,0]=m.r/2;th[1,0]=58/48
 bare=product(deriv(th),1); opt=product(deriv(theta),1)
 out=[solution({k:v for k,v in bare.items() if sum(k)==d}) for d in [2,4,6]]
 out.append(solution({k:v for k,v in opt.items() if sum(k)>0}))
 return ts,f,out,[-s[0,0].sum()*area for s in (bare,opt)]
