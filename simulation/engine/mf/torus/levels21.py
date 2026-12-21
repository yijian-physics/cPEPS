"""Graded Fourier polynomials at specified translation characters. Couplings arise by multiplication."""
import os, time, csv, numpy as np, scipy.linalg as la, hashlib
from count21 import sectors,modes
from pathlib import Path
from functools import lru_cache
from collections import Counter
from multiprocessing import Pool
here=Path(__file__).resolve().parent
out=here/'out';datafile=out/'draws_0.npz'
Ntrain=8192
group=[(s,i,j) for s in (0,1) for i in (1,-1) for j in (1,-1)]
def op(g,k):
 s,u,v=g;x,y=k
 return (u*y,v*x) if s else (u*x,v*y)
def neg(k):return -k[0],-k[1]
def first(k):return k if k>=neg(k) else neg(k)
def key(t):return tuple(sorted(t))
def grade(t):return sum(1+abs(x)+abs(y) for x,y in t)
def model(N):
 L=24;idx=(np.arange(2*L+1)+1)//2;n2=(idx[:,None]**2+idx**2).ravel()
 ix=np.argsort(n2,kind='stable');ind=np.argsort(ix).reshape(2*L+1,-1)
 q=np.pi*n2[ix][:N]/4.;A=1+q/16;om=np.sqrt(A*(q+.25));sd=np.sqrt(.5*A/om)
 return ind,om,sd
def values(x,h,ts):
 # The kinetic action after dividing out the trial state is a sum over independent real modes.
 B,N=x.shape;ind,om,sd=model(N)
 @lru_cache(None)
 def z(k):
    def vec(a):return [(0,1)] if a==0 else [(2*abs(a)-1,2**-.5),(2*abs(a),-1j*np.sign(a)*2**-.5)]
    a=0;b=0
    for i,r in vec(k[0]):
      for j,t in vec(k[1]):
        y=ind[i,j];a=a+(r*t/sd[y])*x[:,y];b=b+(r*t/sd[y])*h[:,y]
    return a,b,om[y]
 @lru_cache(None)
 def F(k,a,b):
    if a==b==0:return 1.
    y,w,_=z(k)
    if k==(0,0):
        assert b==0
        return (y*F(k,a-1,0)-(np.sqrt(a-1)*F(k,a-2,0) if a>1 else 0))/np.sqrt(a)
    if a==0:return np.conj(F(k,b,0))
    return (y*F(k,a-1,b)-(np.sqrt(b)*F(k,a-1,b-1) if b else 0))/np.sqrt(a)
 @lru_cache(None)
 def pair(k,a,b):
    y,w,o=z(k)
    d=np.sqrt(a)*w*F(k,a-1,b) if a else 0.
    if k==(0,0):
        if a>1:d-=o*np.sqrt(a*(a-1))*F(k,a-2,0)
    else:
        if b:d+=np.sqrt(b)*w.conj()*F(k,a,b-1)
        if a*b:d-=2*o*np.sqrt(a*b)*F(k,a-1,b-1)
    return F(k,a,b),d
 P=np.empty((len(ts),B),complex);D=np.empty_like(P)
 for i,t in enumerate(ts):
    p,d=1.,0.
    for k,a,b in factors(t):
        q,e=pair(k,a,b)
        p,d=p*q,d*q+p*e
    P[i]=p;D[i]=d
 return P,D
@lru_cache(None)
def factors(t):
 ct=Counter(t)
 return tuple((k,ct[k],ct[neg(k)] if k!=(0,0) else 0) for k in sorted(set(map(first,t))))
def matrices(P,D,w,e):
 U=P.view(float);V=D.view(float);ww=w.repeat(2);ee=e.repeat(2)
 H=V+ee*U
 W=U*ww
 return np.array([W@U.T,W@H.T])
def transforms(ts,g):
 return tuple(tuple(op(g,k) for k in t) for t in ts)
def fit(S,H,count=8):
 d=1/np.sqrt(S.diagonal())
 s,u=la.eigh(d*S*d[:,None]);assert s.min()>1.e-10*s.max(),(s.min(),s.max())
 q=d[:,None]*u/np.sqrt(s)
 J=q.T@H@q
 E,R=la.eig(J)
 v=[];lam=[]
 for j in np.argsort(E.real):
    if E[j].imag<0:continue
    v.append(R[:,j].real);lam.append(E[j])
    if E[j].imag>0:v.append(R[:,j].imag);lam.append(E[j].conjugate())
    if len(v)>=count:break
 return q@np.array(v[:count]).T,np.array(lam[:count]),s.min()/s.max()
