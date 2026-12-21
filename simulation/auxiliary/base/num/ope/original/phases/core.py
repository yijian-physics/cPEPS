"""Conditional polynomial cache in the eight independent interaction coordinates."""
from pathlib import Path
import os,sys,hashlib,json,time
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
 os.environ[var]='1'
import numpy as np
from scipy.special import roots_hermitenorm,logsumexp
from scipy.linalg import eigh
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'zv/sphere'))
from models.build import state
import estimator
from sampling.generate import SeparableField
from composite import observer,extras
from engine_core import set_theta
def load(f):return json.loads(Path(f).read_text())
def write(p,v):
 p=Path(p)
 tmp=p.with_suffix('.temp')
 tmp.write_text(json.dumps(v,default=lambda x:x.tolist(),indent=1,allow_nan=False))
 tmp.replace(p)
def raw(R,L,stage):
 if stage=='a' and R==4 and L in (16,24):
  f=here.parent/'temp'/f'freshraw{L}.npy'
  if f.exists():return np.load(f,mmap_mode='r')
  return np.concatenate([np.load(here.parent/'zv/fresh'/q)['samples_'+str(int(L==24))] for q in ('samples.npz','samples_extra.npz')]).reshape(-1,2,2,(L+1)**2)
 d=here/f'runs/{stage}{R}'
 f=d/f'samples_L{L}.npy'
 receipt=load(d/'receipt.json')['files'][str(L)]
 with f.open('rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==receipt['sha256']
 return np.load(f,mmap_mode='r').reshape(-1,2,2,(L+1)**2)
def kernel(st):
 L=st['model']['L'];estimator.states[f'L{L}_base']=st
 K=estimator.Kernel(L)
 K.sf=SeparableField(K.m)
 return K
def build(K,obs,z):
 m,a,b,r=K.m,K.a,K.b,K.r
 base=K.prepare(z)
 x,f,mu,etc,shells,p2,p3=base
 n=len(z);N=m.n
 # Eight interaction coefficients. Five directions in the quartic and three in T.
 S=np.zeros((2*n,8,5));H=np.zeros((2*n,8,4,N))
 for j,v in enumerate(m.directions):
  y=f[:,0]*v[0]+f[:,1]*v[1];yy=y*y
  c=K.c[j];sc=1/(6*m.beta**4);ab=v@b;rv=v@r
  q0=sc*y*(yy-3*c);q1=3*sc*ab*(yy-c)
  S[:,j,0]=(sc/4)*(yy*(yy-6*c)@K.W)
  S[:,j,1]=ab*(q0@K.W)
  S[:,j,2]=.5*ab*(q1@K.W)
  avg=(x[:,0,0]*v[0]+x[:,1,0]*v[1])*np.sqrt(m.area)
  S[:,j,3]=sc*ab**3*avg
  S[:,j,4]=.25*sc*ab**4*m.area
  H[:,j,0]=K.sf.from_grid(q0*K.W)*rv
  H[:,j,1]=K.sf.from_grid(q1*K.W)*rv
  H[:,j,2]=3*sc*ab**2*(x[:,0]*v[0]+x[:,1]*v[1])*rv
  H[:,j,3,0]=sc*ab**3*np.sqrt(m.area)*rv[0]
 for j,(i,h) in enumerate(m.quadratic_pairs,5):
  c=(.5 if i==h else 1.)/m.beta**2
  S[:,j,0]=c*np.sum(x[:,i]*x[:,h],axis=1)
  S[:,j,1]=c*(x[:,i,0]*K.shift[h]+x[:,h,0]*K.shift[i])
  S[:,j,2]=c*K.shift[i]*K.shift[h]
  H[:,j,0]=c*(x[:,i]*r[h]+x[:,h]*r[i])
  H[:,j,1,0]=c*(K.shift[i]*r[h,0]+K.shift[h]*r[i,0])
 S=S[:n]+S[n:]
 # polynomial coefficients for .5 h.A.h'
 A=H[:n].transpose(0,2,1,3);B=H[n:].transpose(0,2,1,3)
 prod=(.5*m.A*A.reshape(n,-1,N))@B.reshape(n,-1,N).transpose(0,2,1)
 prod=prod.reshape(n,4,8,4,8)
 q=np.zeros((n,7,8,8))
 for i in range(4):q[:,i:i+4]+=prod[:,i].transpose(0,2,1,3)
 h=H[:n]+H[n:]
 force=h/(2*a['alpha']);force[:,:,:,0]=0
 # Each band covers complete shells, exact angular trace.
 v=[];div=[]
 for j,band in enumerate(K.bands):
  v.extend([mu*m.F**2*band,p2*m.F*band,p3*m.F*band])
  tr=np.sum(K.kvar*m.F**2*band)
  div.extend([tr,0.,3*tr/m.area*(etc[:,1]-m.area*(a['cs']-K.ev.var/m.area))])
  if j==0:
   v.append(mu*a['D']);div.append(K.kvar@a['D'])
 for l in range(1,5):
  band=(m.ell==l)
  v.append(mu*band);div.append(K.kvar@band)
 v=np.stack(v,axis=1)
 if hasattr(K,"extra"):
  add,div2=K.extra.fields(base)
  v=np.concatenate([v,add],axis=1)
  div.extend(div2.T)
 C=v@force.reshape(n,-1,N).transpose(0,2,1)
 C=C.reshape(n,len(div),8,4).transpose(0,1,3,2)
 d0=np.einsum('bij,bj->bi',v,mu)-np.stack(np.broadcast_arrays(*div),axis=-1)
 return dict(S=S.transpose(0,2,1),q=q,h=h[:,:,:,0].transpose(0,2,1),C=C,d0=d0,etc=etc,shell=np.stack(shells,1),O=obs.prepare(base))
class Cache:
 def __init__(self,R,L,z,st=None,batch=32,expanded=True):
  self.R=R;self.L=L;self.n=len(z)
  self.st=state(R,L) if st is None else st
  self.m0=self.st['physical_parameters']['effective_mass']
  K=kernel(self.st);self.K=K
  if expanded:K.extra=extras.make(K)
  ob=observer.make(K);self.meta=ob.metadata
  self.k0=np.r_[K.k,np.zeros(3)]
  self.theta=np.array(self.st['theta'])
  self.p=K.ev.omega[1];self.g=K.m.p.g
  self.d=K.a['D'][0]+K.m.p.r
  self.area=K.m.area
  self.sig=K.ev.sig;self.var=K.ev.var
  self.j=np.r_[2:7,8:11]
  self.scale=np.r_[np.maximum(abs(self.theta[2:7]),1.),[.1,.1,.1]]
  self.ix=np.triu_indices(8)
  self.arr={}
  for i in range(0,len(z),batch):
   b=build(K,ob,z[i:i+batch])
   q=b['q'];q=q+q.swapaxes(-1,-2)
   q[:,:,np.arange(8),np.arange(8)]*=.5
   b['q']=q[:,:,self.ix[0],self.ix[1]]
   for key,w in b.items():
    if i==0:self.arr[key]=np.empty((len(z),*w.shape[1:]))
    self.arr[key][i:i+batch]=w
  self.quads={}
 def params(self,t):
  v=self.theta.copy();v[self.j]+=t*self.scale
  k=self.K.m.action_coefficients(v[:11]);k[5:]-=self.theta[8:11]
  return k,v
 def coords(self,th):return (np.asarray(th)[self.j]-self.theta[self.j])/self.scale
 def quad(self,o,p):
  if (o,p) in self.quads:return self.quads[o,p]
  u,w=roots_hermitenorm(o)
  lw=np.log(w/np.sqrt(2*np.pi))
  P=np.vander(u,7,increasing=True).T.copy()
  cm=estimator.rb.cosine_matrices(self.sig*u,self.var,self.p*np.arange(p))
  mats=np.stack([*cm['powers'],cm['kinetic'],cm['cross']]).reshape(7,o,-1)
  nu=np.arange(9)*self.p
  co=np.cos(self.sig*u[:,None]*nu)*np.exp(-.5*self.var*nu**2)
  si=np.sin(self.sig*u[:,None]*nu[1:])*np.exp(-.5*self.var*nu[1:]**2)
  # Fixed original marginal denominator.
  z=logsumexp(lw-(self.arr['S']@self.k0)@P[:5],axis=1)
  self.quads[o,p]=(P,lw,mats,co,si,z)
  return self.quads[o,p]
 def basis(self,t,o,p,sl=slice(None)):
  P,lw,M,co,si,z=self.quad(o,p)
  k,v=self.params(t);A=self.arr
  logw=lw-(A['S'][sl]@k)@P[:5]-z[sl,None]
  W=np.exp(logw)
  q=(A['q'][sl]@(k[self.ix[0]]*k[self.ix[1]]))
  h=A['h'][sl]@k
  C=A['C'][sl]@k
  C[:,:,0]+=A['d0'][sl]
  return W,q,h,C,M,P,co,si
 def rows(self,t,o=192,p=7,sl=slice(None)):
  W,q,h,C,M,P,co,si=self.basis(t,o,p,sl)
  X=np.stack([W@m for m in M[:5]],axis=1)
  N,X1,X2,X3,X4=X.transpose(1,0,2)
  E,n2,n4,n41,n42=self.arr['etc'][sl].T[:,:,None]
  weak=(E*N+.5*self.d*X2+self.g/24*(n41*X1+n42*X2+X4/self.area)
       +(W*(q@P))@M[0]+W@M[5]+(W*(h@P[:4]))@M[6])
  O=np.einsum('bok,bki->boi',self.arr['O'][sl],X)
  rows=np.concatenate([np.stack([N,weak,X2,X4,n2*N+X2,X2],1),self.arr['shell'][sl,:,None]*N[:,None],
       (n4*N+n41*X1+n42*X2+X4/self.area)[:,None],O],axis=1)
  V=np.stack([(W*P[i])@co for i in range(4)],1)
  U=np.stack([(W*P[i])@si for i in range(4)],1)
  F=assemble(C@V,C@U)
  return rows.reshape(-1,15,p,p),F,max(np.max(W[:,:4].sum(1)),np.max(W[:,-4:].sum(1)))
def assemble(v,u):
 return np.concatenate([u[...,j,:] if j in [1,5,8,17,18,19,20] else v[...,j,:] for j in range(v.shape[-2])],-1)
def run_checks():
 R,L=4,16
 z=raw(R,L,'a')[:64]
 c=Cache(R,L,z)
 for t in [np.zeros(8),np.r_[.02,-.005,.001,.01,-.02,0.,0.,0.]]:
  k,th=c.params(t)
  K=c.K
  b=K.compute(z,k=k[:5])
  r,F,w=c.rows(t,p=5)
  print('control checks',np.max(abs(r[:,:11]-b['rows'])),np.max(abs(F[:,:87]-b['cv'])),w)
if __name__=='__main__':run_checks()
