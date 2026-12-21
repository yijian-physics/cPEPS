import numpy as np
import scipy.special as special
from scipy.optimize import minimize
def link(u,N=24):
 if not N:return u,np.ones_like(u),np.zeros_like(u)
 # log even Taylor polynomial, d log and d2 log, stabilized by Taylor remainder
 assert N%2==0
 large=abs(u)>64
 if np.any(large):
  v,p,q=[np.empty_like(u) for _ in range(3)]
  v[~large],p[~large],q[~large]=link(u[~large],N)
  x=1/u[large];a=special.factorial(N)/special.factorial(np.arange(N,-1,-1))
  D=np.polynomial.polynomial.polyval(x,a)
  r=1/D
  v[large]=N*np.log(abs(u[large]))-special.gammaln(N+1)+np.log(D)
  p[large]=1-r;q[large]=r*(1-r-N*x)
  return v,p,q
 t=special.factorial(N)
 A=np.polynomial.polynomial.polyval(u,1/special.factorial(np.arange(N+1)))
 neg=u< -3
 if neg.any():
  y=-u[neg]
  A[neg]=np.exp(-y)+y**(N+1)/special.factorial(N+1)*special.hyp1f1(1,N+2,-y)
 assert np.all(A>0)
 h=u**N/t/A
 p=1-h
 return np.log(A),p,p*h-u**(N-1)/special.factorial(N-1)/A
def ev(d,b,N=48):
 F,J,G=d['F'],d['J'],d['G']
 base=np.zeros_like(b);base[4 if len(b)<20 else 8]=58/48
 r=b-base
 u=F@r
 val,p,q=link(u,N)
 v=base+p[:,None]*r
 e=d['V']+np.sum((J-.5*np.einsum('bij,bj->bi',G,v))*v,axis=1)+.5*q*((G@r)@r)
 return np.exp(d['ll']-2*(F@base+val)),e,v,u
def norm(w):
 return w/w.sum()
def optim(d,b,mat=None,N=48):
 if mat is None:mat=np.eye(len(b))
 F=d['F'];G=d['G']
 w0,e0,v0,_=ev(d,b,N);w0=norm(w0);e0-=w0@e0
 H=(w0@G.reshape(len(w0),-1)).reshape(len(b),-1)
 H=mat.T@H@mat
 s=H.diagonal()**-.5
 lam,Q=np.linalg.eigh(H*s*s[:,None])
 T=mat@(s[:,None]*Q/np.sqrt(np.maximum(lam,1.e-12)))
 base=np.zeros_like(b);base[4]=58/48
 def loss(z):
  t=b+T@z
  val,p,q=link(F@(t-base),N)
  l2=d['ll']-2*(val+F@base)
  w=norm(np.exp(l2-l2.max()))
  v=base+p[:,None]*(t-base)-v0
  gv=np.einsum('bij,bj->bi',G,v)
  dE=e0+.5*np.sum(gv*v,axis=1);delta=w@dE
  return delta,((w*p)@gv+(w*(q*(gv@(t-base))-2*p*(dE-delta)))@F)@T
 sol=minimize(loss,np.zeros(mat.shape[1]),jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':50})
 return b+T@sol.x,sol.fun,np.linalg.norm(sol.jac)
