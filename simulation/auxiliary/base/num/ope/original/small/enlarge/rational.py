"""Three exact nonlocal quadratic additions to the two-field auxiliary action.
Use with the sibling phases/ and assessment/ packages. No production data read on import.
"""
from pathlib import Path
import os,sys,json,hashlib,time
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
sys.dont_write_bytecode=True
here=Path(__file__).resolve().parent
project=here.parents[1]
sys.path.insert(0,str(project/'phases'))
import core,engine
from core import kernel,state,extras,observer,assemble,write,load
from engine import train, chunks, meas
from optimize import support, regular
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
root=Path(os.environ.get('SMALL_RAW','/dev/shm/small'))
lam=np.array([.25,2.,64.])
vbar=np.array([.5,.5])
scale_extra=np.array([.1,.15,.5])
def filters(R,m):
 q=m.ell*(m.ell+1)/R**2
 return q/(q+lam[:,None])
def build(K,obs,z,R):
 m,a,b,r=K.m,K.a,K.b,K.r
 base=K.prepare(z)
 x,f,mu,etc,shells,p2,p3=base
 n=len(z);N=m.n
 # Five quartic, three local quadratic and three rational quadratic directions.
 S=np.zeros((2*n,11,5));H=np.zeros((2*n,11,4,N))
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
 # Per-layer additional action sum over n of f(q_n) (v.x_n)^2/(2 beta^2).
 # f(0)=0 removes all auxiliary zero-coordinate contributions. The
 # translated physical derivative is (v.x_n) f(q_n) (v.r_n) / beta^2.
 V=x[:,0]*vbar[0]+x[:,1]*vbar[1]
 Kq=filters(R,m)/m.beta**2
 S[:,8:,0]=.5*(V*V)@Kq.T
 H[:,8:,0]=V[:,None,:]*(Kq*(vbar@r))
 S=S[:n]+S[n:]
 # polynomial coefficients for .5 h.A.h'
 A=H[:n].transpose(0,2,1,3);B=H[n:].transpose(0,2,1,3)
 prod=(.5*m.A*A.reshape(n,-1,N))@B.reshape(n,-1,N).transpose(0,2,1)
 prod=prod.reshape(n,4,11,4,11)
 q=np.zeros((n,7,11,11))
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
 C=C.reshape(n,len(div),11,4).transpose(0,1,3,2)
 d0=np.einsum('bij,bj->bi',v,mu)-np.stack(np.broadcast_arrays(*div),axis=-1)
 return dict(S=S.transpose(0,2,1),q=q,h=h[:,:,:,0].transpose(0,2,1),C=C,d0=d0,etc=etc,shell=np.stack(shells,1),O=obs.prepare(base))
class Nested(core.Cache):
 def __init__(self,R,L,z,st=None,batch=32,expanded=True):
  self.R=R;self.L=L;self.n=len(z)
  self.st=state(R,L) if st is None else st
  self.m0=self.st['physical_parameters']['effective_mass']
  K=kernel(self.st);self.K=K
  if expanded:K.extra=extras.make(K)
  ob=observer.make(K);self.meta=ob.metadata
  self.k0=np.r_[K.k,np.zeros(6)]
  self.theta=np.array(self.st['theta'])
  self.p=K.ev.omega[1];self.g=K.m.p.g
  self.d=K.a['D'][0]+K.m.p.r
  self.area=K.m.area
  self.sig=K.ev.sig;self.var=K.ev.var
  self.j=np.r_[2:7,8:11]
  self.scale=np.r_[np.maximum(abs(self.theta[2:7]),1.),[.1,.1,.1]]
  self.ix=np.triu_indices(11)
  self.arr={}
  for i in range(0,len(z),batch):
   b=build(K,ob,z[i:i+batch],R)
   q=b['q'];q=q+q.swapaxes(-1,-2)
   q[:,:,np.arange(11),np.arange(11)]*=.5
   b['q']=q[:,:,self.ix[0],self.ix[1]]
   for key,w in b.items():
    if i==0:self.arr[key]=np.empty((len(z),*w.shape[1:]))
    self.arr[key][i:i+batch]=w
  self.quads={}
 def params(self,t):
  v=self.theta.copy();v[self.j]+=t[:8]*self.scale
  k=self.K.m.action_coefficients(v[:11]);k[5:]-=self.theta[8:11]
  return np.r_[k,t[8:]*scale_extra],v
def grad_chunk(c,B,t,dm,o=96,p=7,sl=slice(None),grad=True):
 # compressed average of controlled matrices via transposed quadrature
 W,q,h,C,M,P,co,si=c.basis(t,o,p,sl)
 n=len(W);d=c.arr
 E,n2,n4,n41,n42=d['etc'][sl].T
 A=np.c_[np.ones(n),E+.5*dm*n2,n41*c.g/24,n42*c.g/24+.5*(c.d+dm),q,h,C.reshape(n,-1)]
 F=A.T@W/n
 N=F[0]@M[0]
 H=F[1]@M[0]+F[2]@M[1]+F[3]@M[2]+F[0]@(c.g/(24*c.area)*M[4]+M[5])
 H+=np.sum(F[4:11]*P,axis=0)@M[0]+np.sum(F[11:15]*P[:4],axis=0)@M[6]
 feats=np.sum(F[15:].reshape(-1,4,o)*P[:4],axis=1)
 ctrl=assemble(feats@co,feats@si)
 B0=B[:,0,:p,:p].reshape(len(B),-1)
 B1=(B[:,1,:p,:p]+.5*dm*B[:,4,:p,:p]).reshape(len(B),-1)
 N=(N-ctrl@B0).reshape(p,p);H=(H-ctrl@B1).reshape(p,p)
 e,v=eigh((H+H.T)*.5,(N+N.T)*.5)
 if not grad:return e[0],v[:,0]
 cc=np.outer(v[:,0],v[:,0]).ravel()
 g=(M@cc)
 b=(B1-e[0]*B0)@cc
 df=[];i=0
 for j in range(C.shape[1]):
  s=si if j in [1,5,8,17,18,19,20] else co
  df.append(-(s@b[i:i+s.shape[1]]));i+=s.shape[1]
 adj=np.vstack([g[5]+c.g/(24*c.area)*g[4]-e[0]*g[0],g[:3],P*g[0],P[:4]*g[6],(np.array(df)[:,None,:]*P[:4]).reshape(-1,o)])
 # derivative w.r.t. S_j and q,h,C polynomial coefficients
 Sgrad=-(W*(A@adj))@P[:5].T
 dk=np.einsum('bn,bnk->bk',Sgrad,d['S'][sl])
 wq=W@adj[4:].T
 dk+=np.einsum('bn,bnk->bk',wq[:,7:11],d['h'][sl])
 dk+=np.einsum('bn,bnk->bk',wq[:,11:],d['C'][sl].reshape(n ,-1,11))
 dkq=np.einsum('bn,bnk->bk',wq[:,:7],d['q'][sl])
 k,vv=c.params(t)

 J=np.eye(11)[:,c.ix[0]]*k[c.ix[1]]+np.eye(11)[:,c.ix[1]]*k[c.ix[0]]
 dk+=dkq@J.T
 dx=np.c_[dk[:,:8]@(c.K.m.action_parameter_jacobian(vv[:11])[:,np.r_[0:5,6:9]]*c.scale),dk[:,8:]*scale_extra]
 return e[0],dx.mean(0),v[:,0],dx
def raw(L,tag):
 d=root/(tag+'2')
 f=d/f'samples_L{L}.npy'
 r=load(d/'receipt.json')['files'][str(L)]
 with f.open('rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==r['sha256']
 return np.load(f,mmap_mode='r').reshape(-1,2,2,(L+1)**2)
def center(L):
 fit=load(project/f'phases/refined/p2_{L}.json')
 return np.r_[fit['center'],np.zeros(3)]
def cache(L,tags):
 tic=time.monotonic()
 z=[raw(L,tag) for tag in tags]
 c=Nested(2,L,np.concatenate(z) if len(z)>1 else z[0])
 print('cache',L,tags,c.n,time.monotonic()-tic,flush=True)
 return c
if __name__=='__main__':
 L=12
 z=raw(L,'a')[:256];a=core.Cache(2,L,z);c=Nested(2,L,z)
 t=center(L)
 A=a.rows(t[:8]);C=c.rows(t)
 print('zero',max(abs(x-y).max() for x,y in zip(A,C)))
 t[8:]=[.02,-.2,.12]
 B=np.load(project/'phases/refined/B2_12.npy')
 e,g,_,_=grad_chunk(c,B,t,0,o=192)
 M=chunks(c,B,t).mean(0)
 print('energy',e,meas(M,2,0)[0][0])
 def en(t):return meas(chunks(c,B,t).mean(0),2,0)[0][0]
 eps=1e-5
 g2=np.array([(en(t+d)-en(t-d))/(2*eps) for d in np.eye(11)*eps])
 print(g,g2,abs(g-g2).max())
