"""Fit a new recursive vacuum. One process per parameter set, with forked field batches."""
import os,sys,time,multiprocessing as mp, numpy as np
from pathlib import Path
import scipy.optimize as opt
from series import link,optim,ev
import single as sph,larger as lg, features as ft
import flat as flat, tw, core
from types import SimpleNamespace
from functools import lru_cache
from scipy.special import roots_legendre
here=Path(__file__).resolve().parent
def powers(ts,m,d):
 e=np.geomspace(d*.5,d*m.w.max(),1000)
 A=np.exp(-np.outer(e-.5*d,ts))*e[:,None]
 Y=(.5*d/e[:,None])**np.arange(1,5)*e[:,None]
 C=np.linalg.lstsq(A,Y,rcond=1.e-13)[0]
 if d==4:
  C[:,0]=opt.nnls(A,Y[:,0],maxiter=500)[0]
  assert min(C[:,0])>=0
 assert np.max(abs(A@C-Y))<1.e-6,(d,np.max(abs(A@C-Y)))
 return C
def setup(id,L=None):
 global geo,R,tag,m,of,ts,terms,C,sz,baseid,low0
 tag=id;geo=id[0];baseid=int(id[1:]);R=baseid/100
 of=Path('output')/id;of.mkdir(exist_ok=True,parents=True)
 ts=np.geomspace(.0001,14.,36) if id in ('s300','t200') else np.geomspace(.00035,13.,28)
 if geo=='s':
  if L is None:L=72 if baseid==300 else round(12*R)
  mass=.235 if baseid==300 else .2188+.147/R**2
  sr=np.load(f'sphere/archive/work/spectroscopy/inputs/sphere{baseid}_cpeps.npz')
  r=mass+float(sr['r']-sr['mass'])
  m=ft.m=lg.m=sph.Extended(baseid,L,dict(R=R,physical_r=r))
  m.flow=sph.Proposal(SimpleNamespace(m=m))
  lg.num=3;lg.params=[]
  for s in ts:
   ll=lg.wavenumber2(s,lg.shell(m)[1],L,21)
   G=(6*ll+2)//4
   a,b=lg.grid(R,G,ll)
   n=(ll+1)**2;f=m.b.F[:n]*np.exp(-s*(m.w[:n]-.5))
   c=(.5*f*f/m.a[:n]).sum()/m.area;d=(f*f*m.A[:n]).sum()/m.area
   lg.params.append((ll,G,c,d,a,b,f))
  lg.co=np.array([powers(ts,m,d) for d in (4,6)])
  filt=m.b.F;C=m.b.wick;sz=100
 else:
  if L is None:L=24 if baseid==200 else round(6*R)
  m=flat.m=core.Model(baseid,L)
  setup_torus_flow()
  terms=[]
  for d in (4,6):
   for t,row in zip(ts,powers(ts,m,d)):
    ell=np.arange(m.W+1);q=ell**2*np.pi/R**2
    u=int(np.sum(t*(np.sqrt((q+.25)*(1+q/16))-.5)<28))-1
    terms.append((m.plan(dict(t=t,L=u,d=d)),row,slice(4,8) if d==4 else slice(8,12)))
  filt=m.F;C=m.C;sz=np.searchsorted(m.n2,81,side='right')
 m.F=filt;m.L=L;m.sa=np.sqrt(m.A)
 assert len(filt)==m.n
 low0=filt[:,None]**2*(.5/m.w[:,None])**np.arange(1,5)
 print(tag,L,m.n,m.r,sz,flush=True)
def setup_torus_flow():
 if baseid==200:
  flat.mt.b=flat.Basis()
 else:
  ref=core.Model(200)
  coef=flat.read(200,0)
  q=np.interp(m.q[m.ind],ref.q[ref.ind],coef[:-4])
  q[m.sh==0]=float(np.interp(R,[1.5,2.,2.5,3.,3.5],[-.09,coef[0],-.145,-.154,-.16]))
  flow=flat.Flow(m,np.r_[q,coef[-4:]])
  flat.mt.b=SimpleNamespace(flow=flow,source=lambda j,n:flow.draw(np.random.default_rng(j),n,22,5.,.13))
def draw(j):
 if geo=='s':return sph.source(20000000+baseid*10000+j,m)
 return flat.mt.b.source(1420000000+baseid*10000+j,128)
def basefeat(x):
 B=len(x)
 if geo=='s':
  val,dr,gr=ft.feat(x,2,n=4) if m.L==72 else quad(x)
  V=np.empty((2,B,len(ts)));H=np.empty_like(V);Z=np.zeros((2,B,m.n,len(ts)))
  for j,(L,G,c,d,a,b,f) in enumerate(lg.params):
   n=len(f);v=np.empty((2,B));lp=np.empty_like(v);g=np.empty((2,B,n))
   lg.lib.multi(B,m.n,L,G,3,c,d,*[r.ctypes.data for r in [a,b,f,x,v,g,lp]])
   V[:,:,j]=v;H[:,:,j]=lp-np.einsum('kij,ij,j->ki',g,x[:,:n],m.w[:n])
   Z[:,:,:n,j]=g*m.sa[:n]
  return np.column_stack([val,*(V@lg.co)]),np.column_stack([dr,*(H@lg.co)]),np.concatenate([gr,*((Z.reshape(2,-1,len(ts))@lg.co).reshape(2,B,m.n,4))],2)
 f=np.zeros((B,12));j=f.copy();z=np.zeros((B,m.n,12))
 f[:,:4],j[:,:4],z[:,:,:4]=quad(x)
 for p,c,k in terms:
  ix=p[1][2];v,h,g=m.op(x,p)
  f[:,k]+=v[:,None]*c
  j[:,k]+=(h-((x[:,ix]*m.w[ix])*g).sum(1))[:,None]*c
  z[:,ix,k]+=(g*m.sa[ix])[:,:,None]*c
 return f,j,z
def quad(x):
 y=x*x-.5/m.a
 return y@low0,(-2*m.w*y)@low0,2*(x*m.sa)[:,:,None]*low0
def correction(parent):
 global b0,avg
 b0=parent
 if geo=='s':
  oldExt=sph.Extended;sph.physical=lambda:m;sph.Extended=lambda *a,**kw:m
  sph.start(L=m.L,cap=m.L,theta=b0.reshape(3,4));avg=sph.averages[1];sph.Extended=oldExt
 else:
  tw.initW(parent.reshape(3,4),cap=m.L);avg=tw.avg
def feats(x,useW):
 F,J,Z=map(np.concatenate,zip(*(basefeat(u) for u in np.array_split(x,(len(x)+31)//32))))
 if useW:
  if geo=='s':
   W,_,der=sph.evalall(x);W=W[:,3];der=der[:,3,:]
  else:W,der=map(np.concatenate,zip(*(tw.calc(u) for u in np.array_split(x,(len(x)+15)//16))))
  J=np.c_[J,.5*np.sum((Z@b0)**2,1)-avg]
  F=np.c_[F,W];Z=np.concatenate([Z,der[:,:,None]],axis=2)
 return F,J,Z
def fields(j,useW):
 x,ll=draw(j)
 V=m.b.energy(x) if geo=='s' else m.V(x)
 V2=.5*((x*x)@(m.F**2)-m.area*C)
 F,J,Z=feats(x,useW)
 return dict(F=F,J=J,G=Z.transpose(0,2,1)@Z,ll=ll,V=V,V2=V2,x=x[:,:sz].copy(),z=Z[:,:sz].astype('f'))
def initfit(d):
 f=d['F'];J=d['J'];G=d['G']
 b=np.zeros(12)
 for i in range(10):
  l=d['ll']-2*(f@b);w=np.exp(l-l.max());w/=w.sum()
  gb=G@b;e=d['V']+(J-.5*gb)@b
  A=J-gb; A-=w@A;e-=w@e
  scale=np.sqrt(w@(A*A));X=A/scale;lam=max(10.**(-4-i),1.e-12)
  b+=min(.6+.3*i,1)*np.linalg.solve((X.T*w)@X+lam*np.eye(12),-X.T@(w*e)-lam*scale*b)/scale
 print('init',b)
 return b
def batch(j):
 return fields(j,mode)
def sample(start,n,workers,useW):
 global mode
 mode=useW;t=time.time()
 with mp.Pool(workers) as p:
  a=[]
  for k,r in enumerate(p.imap(batch,range(start,start+n))):
   if not useW:r={k:v for k,v in r.items() if k in ('F','J','G','ll','V')}
   a.append(r)
   if k%12==0 or k+1==n:print('sample',tag,useW,k+1,n,round(time.time()-t,2),flush=True)
  return {k:np.concatenate([x[k] for x in a]) for k in a[0]}
def fit(n,workers):
 path=of/'parent.npy'
 if not path.exists():
  d=sample(0,n,workers,False);u,change,grad=optim(d,initfit(d))
  w,e,v,y=ev(d,u)
  print('parent',u,grad,'E',w@e/w.sum(),'ESS',w.sum()**2/(w@w),min(y),max(y))
  assert np.isfinite(u).all();np.save(path,u);del d
 u=np.load(path);correction(u)
 if not (of/'new.npz').exists():
  d=sample(0,n,workers,True);b,change,grad=optim(d,np.r_[u,0.])
  w,e,v,y=ev(d,b)
  print('final',b,grad,'E',w@e/w.sum(),'ESS',w.sum()**2/(w@w),'change',change,min(y),max(y))
  assert np.isfinite(b).all()
  np.savez(of/'new.npz',parent=u,b=b,n=n,L=m.L)
  cache(d,of/'train.npz',b)
def cache(d,path,b):
 w,e,v,y=ev(d,b)
 z=np.einsum('bij,bj->bi',d['z'],v)
 h=m.w[:sz]*d['x']+m.sa[:sz]*z
 np.savez(path,w=w,e=e,h=h,x=d['x'],V=d['V2'],y=y)
if __name__=='__main__':
 setup(sys.argv[1]);fit(int(sys.argv[2]),int(sys.argv[3]))
