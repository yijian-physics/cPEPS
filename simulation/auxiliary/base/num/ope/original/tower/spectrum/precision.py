"""Per-matrix angular Stein controls, with distinct fitting and evaluation draws."""
from spinritz import *
from collections import Counter
from scipy.sparse import coo_matrix
def mass(i,b,xi):return b+xi/(i/100)**2
def target(i,b,xi,kind='mean'):
 m=mass(i,b,xi)
 grid=load(path.parent/f'ground/grid{i}.json')[kind]
 import scipy.interpolate as itp
 data=sorted(grid.values(),key=lambda d:d['m'])
 ms=np.array([w['m'] for w in data])
 if not (ms[0]-1e-8<=m<=ms[-1]+1e-8):raise ValueError((m,ms))
 d={k:itp.CubicSpline(ms,np.array([w[k] for w in data]),axis=0)(m) for k in ['theta','src','t','dm']}
 d['m']=m;d['xi']=xi;d['b']=b
 return d
class Controlled(Matrix):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self.cv=True
  a=self.a
  # Trace of the Hessian against the prior covariance of the nonzero mean.
  arr=[]
  for j,(N,G) in enumerate(a.polys):
   for t,v in N.items():
    for i,count in Counter(t).items():
     if count<2:continue
     u=list(t);u.remove(i);u.remove(i)
     arr.append((j,a.mons.index(tuple(u)),v*count*(count-1)*self.K.kvar[i]))
  j,k,v=np.array(arr).T
  self.lapk=coo_matrix((v,(j.astype(int),k.astype(int))),shape=(a.dim,len(a.mons))).tocsr()
  self.par=np.array([(len(a.channels[J][l])+len(a.channels[J][k]))%2 for J,l,k in a.pairs])
 def features(self,W,ctr):
  mu,h,M=self.aux;K=self.K;c=self.c;n=self.a.n
  x=mu[:,:n].copy();x[:,0]=1
  y=x.T[self.a.powers[0]].copy()
  for v in self.a.powers[1:]:y*=x.T[v]
  tr=(self.lapk@y).T
  force=h/(2*K.a['alpha']);force[:,0]+=mu;force[:,:,0]=0
  pol=np.einsum('bli,bai->bal',force[:,:,:n],M['grad'])
  pol[:,:,0]-=tr
  # Low scalar harmonics, switching to odd insertions for odd polynomials.
  F=[]
  for mode,mask in enumerate([self.par==0,self.par==1]):
   ix=np.flatnonzero(mask)
   if not mode:ix=ix[ix!=0]
   freq=c.p*(np.arange(3)+mode*.5)
   trigs=(np.sin if mode else np.cos)(self.P[1,:,None]*c.sig*freq)*np.exp(-.5*c.var*freq**2)
   u=np.stack([(W*p)@trigs for p in self.P[:4]],1)
   F.append((pol[:,ix]@u).reshape(len(mu),-1))
  for mode,sub in [(0,[0,3]),(1,[1])]:
   freq=c.p*(np.arange(7)+mode*.5)
   trigs=(np.sin if mode else np.cos)(self.P[1,:,None]*c.sig*freq)*np.exp(-.5*c.var*freq**2)
   u=np.stack([(W*p)@trigs for p in self.P[:4]],1)
   F.append((ctr[:,sub]@u).reshape(len(mu),-1))
  return np.hstack(F)
 def rows(self,z):
  W,N,e0,e1,e2,m0,q,h0,V,ctr,dctr=self.factors(z)
  P=self.P;G=self.c.g/24/self.c.area
  F=self.features(W,ctr)
  result=np.empty((len(z),2,3,self.a.dim,self.p**2))
  # Analytic starting point with the differentiated angular multiplier restored.
  for (u,v),idx in self.groups.items():
   for parity in range(2):
    M=self.trig[parity^u,parity^v]
    wt=[W@w for w in M[:3]]
    H=W@(G*M[4]+M[5])+(W*(q@P))@M[0]+(W*(h0@P[:4]))@M[6]
    for j in range(3):H-=(W*(ctr[:,j]@P[:4]))@M[j]
    d=.5*wt[2]-(W*(ctr[:,3]@P[:4]))@M[0]
    vv=np.stack([(W*p)@M[0] for p in P[:4]],1)
    Q=N[:,idx,None]
    r=Q*H[:,None]+V[:,idx]@vv
    for j,E in enumerate([e0,e1,e2]):r+=(E[:,idx]+dctr[:,j,idx])[:,:,None]*wt[j][:,None]
    result[:,parity,0][:,idx]=Q*wt[0][:,None]
    result[:,parity,1][:,idx]=r
    result[:,parity,2][:,idx]=(m0[:,idx]+dctr[:,3,idx])[:,:,None]*wt[0][:,None]+Q*d[:,None]
  return F,result.reshape(len(z),2,3,self.a.dim,self.p,self.p)
def fit(spec,z):
 n=len(z);G=0.;T=0.;S=0.;Y=0.
 for i in range(0,n,128):
  zz=z[i:i+128];f,y=spec.rows(zz)
  if not i:
   u=spec.integrate(zz)
   np.testing.assert_allclose(y.mean(0),u[:,[0,2,4]],atol=1e-10,rtol=1e-10)
  a=y.reshape(len(y),-1);G+=f.T@f;T+=f.T@a;S+=f.sum(0);Y+=a.sum(0)
 G-=np.outer(S,S/n);T-=np.outer(S,Y/n)
 assert G.diagonal().min()>0
 return np.linalg.solve(G+.004*np.diag(G.diagonal()),T)
def get(tag):
 if tag in ['a175','b175']:
  import rawdata
  rawdata.cache=path.parent/'ground/temporary'
  return rawdata.check(tag)
 return check(tag)
def calculate(i,limit,mode,b=None,xi=None):
 valid={100:'e100',150:'b150',175:'b175',200:'e200',225:'b225'}[i]
 tr='a'+str(i);z=get(tr)
 if mode=='final':
  sys.path.insert(0,str(path.parent/'hold'))
  from drawhold import readhold
  valid='v'+str(i);v=readhold(i)
  s=load(path.parent/f'hold/state{i}.json')
  law=load(path.parent/'hold/law.json');b=law['b'];xi=law['xi']
  assert abs(s['m']-mass(i,b,xi))<1e-12
 else:v=get(valid)
 if mode=='common':s=source(i)
 elif mode=='final':pass
 else:s=target(i,b,xi)
 tic=time.process_time()
 spec=Controlled(i,s['t'],s['dm'],z,limit=limit)
 np.testing.assert_allclose(spec.c.params(spec.t)[1],s['theta'],atol=2e-11)
 f=path/(mode+str(limit)+'_'+valid)
 a=fit(spec,z)
 print('trained',i,a.shape,time.process_time()-tic,flush=True)
 # Fold coefficients into block sums. Separate controls for every entry.
 mats=[];orig=[];FF=[]
 for j in range(0,len(v),256):
  zz=v[j:j+256]
  spec.retain=True;u=spec.integrate(zz)[:,[0,2,4]]
  W,ctr=spec.kept
  F=spec.features(W,ctr).mean(0)
  if not j:
   new=Matrix(i,s['t'],s['dm'],z,order=256,limit=limit)
   gh=np.max(abs(u-new.integrate(zz)[:,[0,2,4]]));del new
   print('GH',gh,flush=True)
  mats.append(u-(F@a).reshape(u.shape))
  orig.append(u);FF.append(F)
  if j%4096==0:print('val',j,time.process_time()-tic,flush=True)
 meta=dict(p=spec.p,frequency=spec.c.p,L=spec.c.L,R=i/100,dm=spec.dm,m=spec.c.m0+spec.dm,t=s['t'],theta=s['theta'],src=s['src'],which=mode,b=b,xi=xi,tag=valid,train=tr,step=256,limit=limit,gh=gh,cpu=time.process_time()-tic,channels=spec.a.channels,pairs=spec.a.pairs)
 np.savez_compressed(str(f)+'.npz',mat=np.stack(mats),original=np.stack(orig),features=np.stack(FF))
 write(str(f)+'.json',meta)
 print('completed',i,spec.c.m0+spec.dm,meta['cpu'],flush=True)
if __name__=='__main__':
 b=os.environ.get('BM');xi=os.environ.get('XI')
 for arg in sys.argv[1:]:
  i,L,mode=arg.split('_')
  calculate(int(i),int(L),mode,float(b) if b else None,float(xi) if xi else None)
