"""Rebuild the direct squared-overlap estimate from block measurements."""
import math
import numpy as np
from scipy.stats import t as student
from scipy.optimize import brentq
from .core import load

def upper(y,x=None,alpha=.0025):
 n=len(y)
 if x is None:x=np.ones_like(y)
 t=student.isf(alpha,n-1);z=y.sum()/x.sum();s=np.std(y-z*x,ddof=1)/math.sqrt(n)/x.mean()
 assert x.mean()>t*x.std(ddof=1)/math.sqrt(n)
 def eq(k):
  u=y-k*x
  return u.mean()+t*u.std(ddof=1)/math.sqrt(n)
 if s==0:return np.r_[z,s,z]
 return np.r_[z,s,z+brentq(lambda v:eq(z+v*s),0,500)*s]
def groups(x):return x.reshape(-1,4,*x.shape[1:]).sum(1)
def bound(val,sphere):
 if sphere:T,t,M,c,k=3.30,1.36,3,1/9,73
 else:T,t,M,c,k=2.64,.8,8,np.pi/4,25
 rest=val['Z']+val.get('dZ',0)-np.exp(-T*val['dE'])
 if not 0<rest<1:return dict(F=None)
 g=-np.log(rest)/T
 b=np.exp(t*g)/g**2
 assert 0<t*g<1
 x=brentq(lambda k:np.log(.5*t*b)+3*np.log(k)-t*k,3/t,100/t)
 a=x**-2-b*np.exp(-t*x)+1e-13
 assert a>0
 low=np.sqrt(a*val['V']+b*max(val['C'],0.))
 high=np.sqrt(val['B2'])+sum(np.sqrt(val[k]) for k in ('Br2','BW2','grad2'))/g
 pole=np.sqrt(M*(15.75/(4*c))**14*k**(-27)*(1+k/26))
 return dict(gamma=g,a=a,b=b,low=low,high=high,pole=pole,F=max(0.,1-(low+high+pole)**2))
def estimate(folder, tag):
 sphere=tag=='s300'
 raw=load(folder/'fidelity.npz')
 z,dz,w,p=(raw[k] for k in ('Z','dZ','moments','paths'))
 w=groups(w)
 S={'Z':(z,np.ones_like(z)),'C':(p[:,3],p[:,0])}
 if sphere:S.update(dZ=(dz,np.ones_like(dz)))
 S.update({k:(w[:,idx],w[:,0]) for k,idx in zip(['dE','V','B2','Br2','BW2','grad2'],[1,2,4,5,6,7])})
 V={k:upper(y,x) for k,(y,x) in S.items()}
 peak={}
 for k,(y,x) in S.items():
  z0=y-y.sum()/x.sum()*x
  peak[k]=np.max(z0*z0)/(z0@z0)
 a=dict(stats=V,peak=peak,centers=len(p),arms=64,fields=512*len(w),traces=len(z)*40,corrections=len(dz)*40)
 for name,h in [('joint',1.),('margin200',2.)]:
  a[name]=bound({k:r[0]+h*(r[2]-r[0]) for k,r in V.items()},sphere)
 a['ZU']=V['Z'][2]+(V['dZ'][2] if sphere else 0)
 return a
