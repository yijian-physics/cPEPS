"""Profile the variational source and differentiate the conditional quotient."""
from cache import *
from scipy.optimize import minimize,brentq
from scipy.stats import t as student
Xstar=.20877513013376903
Pmax=7
def initial(c):
 if c.R==4 and c.L in [16,24]:
  return c.coords(load(here.parent/'zv/RESUME.json')['states'][str(c.L)]['theta'])
 return np.zeros(8)
def train(c,t,p=Pmax,o=192,ridge=.002):
 # centered sample regression for the zero-mean corrections, using training only
 FF=0.;FX=0.;F=0.;X=0.
 for j in range(0,c.n,512):
  r,f,_=c.rows(t,o,p,slice(j,j+512))
  x=r.reshape(len(f),-1)
  FF+=f.T@f; FX+=f.T@x; F+=f.sum(0);X+=x.sum(0)
 G=FF-np.outer(F,F/c.n)
 return np.linalg.solve(G+ridge*np.diag(G.diagonal()),FX-np.outer(F,X/c.n)).reshape(len(F),15,p,p)
def correct(r,f,B):
 return r-(f@B.reshape(len(B),-1)).reshape(r.shape)
def calc(M,dm=0,p=None):
 N,H=M[0,:p,:p],M[1,:p,:p]+.5*dm*M[4,:p,:p]
 return eigh((H+H.T)*.5,(N+N.T)*.5)
def meas(M,R,dm,p=None):
 e,v=calc(M,dm,p);c=v[:,0]
 y=c@M[:,:len(c),:len(c)]@c
 l=np.arange(5);a=1+l*(l+1)/(4*R)**2
 s=y[5:10]/((2*l+1)*np.sqrt(a))
 D=s[:-1]-s[1:]
 P=y[12:15].copy();P[0]-=y[11]**2
 C=P[0]-1.5*P[1]+.5*P[2]
 k=s/a**1.5
 q=np.arange(4);der=-np.diff(np.r_[0.,np.arange(1,5)*np.diff(k)])
 wick=1.5/(4*np.pi*R**2)*np.sum(der**2/(2*q+1))
 return np.array([e[0],D[1]/D[0],1-y[3]/(3*y[2]**2),(P[1]-P[2])/(P[0]-P[1]),C,C-wick,D[0],D[1],P[0]-P[1],P[1]-P[2],D[2]/D[1],D[3]/D[2],e[1]-e[0],y[2],y[4],*P,*s]),c/c[0]
names=['energy','X','U','Q','C','CminusWick','D0','D1','P01','P12','Z','W','source_gap','phi00_second','normal2','P0','P1','P2','S0','S1','S2','S3','S4']
def root(M,R,p=None):
 def G(dm):
  y,_=meas(M,R,dm,p)
  return y[7]-Xstar*y[6]
 s=max(.16,.35*(2/R)**1.5)
 if G(-s)*G(s)<0:
  mid=brentq(G,-s,s,xtol=2e-13)
 else:
  grid=np.linspace(-s,s,33);g=[G(t) for t in grid]
  br=[(a,b) for a,b,x,y in zip(grid,grid[1:],g,g[1:]) if x<0 and y>=0]
  if not br:raise ValueError(('root',min(g),max(g)))
  mid=brentq(G,*min(br,key=lambda ab:abs(sum(ab))))
 y,c=meas(M,R,mid,p)
 if min(y[6:8])<=0:raise ValueError('unphysical')
 return mid,y,c
def chunks(c,B,t,p=Pmax,o=192,b=64):
 result=[]
 for i in range(0,c.n,b*4):
  r,f,w=c.rows(t,o,p,slice(i,i+b*4))
  y=correct(r,f,B[:,:,:p,:p])
  result.append(y.mean(0))
 return np.array(result)
def jacobian(c,t):
 k,v=c.params(t)
 return c.K.m.action_parameter_jacobian(v[:11])[:,np.r_[0:5,6:9]]*c.scale
def fast(c,B,t,dm,o=96,p=Pmax,sl=slice(None),grad=True):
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
 dk+=np.einsum('bn,bnk->bk',wq[:,11:],d['C'][sl].reshape(n,-1,8))
 dkq=np.einsum('bn,bnk->bk',wq[:,:7],d['q'][sl])
 k,vv=c.params(t)
 mat=np.zeros((8,8,8))
 J=np.eye(8)[:,c.ix[0]]*k[c.ix[1]]+np.eye(8)[:,c.ix[1]]*k[c.ix[0]]
 dk+=dkq@J.T
 dx=dk@jacobian(c,t)
 return e[0],dx.mean(0),v[:,0],dx
def hess(c,B,t,dm,o=96,p=Pmax,eps=3e-5,sl=slice(None)):
 D=np.eye(8)*eps
 K=np.stack([(fast(c,B,t+d,dm,o,p,sl)[1]-fast(c,B,t-d,dm,o,p,sl)[1])/(2*eps) for d in D])
 return (K+K.T)*.5
def probe(c):
 t=initial(c);start=time.process_time();B=train(c,t)
 M=chunks(c,B,t).mean(0)
 dm,y,_=root(M,c.R)
 print('root',c.R,c.L,dm+c.m0,y[:14],flush=True)
 for o in [96,192]:
  tic=time.process_time();e,g,v,d=fast(c,B,t,dm,o)
  print(o,'time',time.process_time()-tic,'error',e-y[0],'g',g,'s',d.reshape(-1,256,8).mean(1).std(0)/np.sqrt(c.n/256-1),flush=True)
  u=np.linspace(-1,1,8)*1.e-5
  print('graderr',(fast(c,B,t+u,dm,o,grad=False)[0]-fast(c,B,t-u,dm,o,grad=False)[0])/2/(g@u)-1)
 H=hess(c,B,t,dm)
 print('H eigen',np.linalg.eigvalsh(H),'diag',H.diagonal(),'newton',-np.linalg.solve(H,g),'time',time.process_time()-start)
if __name__=='__main__':probe(get(*map(int,sys.argv[1:])))
