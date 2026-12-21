# Launch from the frozen mass calibration directory
import numpy as np, sys,os,time,hashlib
from pathlib import Path
import multiprocessing as mp
from scipy import linalg as la
here=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path.cwd()))
import generate as g,calculate as a,hmass as hm,evaluate67 as ev,series,simulate
import evaluate as poly
tag=sys.argv[1]
sphere=tag[0]=='s'
output=here/'samples'/(tag+'.npz')
maps=here/'maps'/(tag+'.npz')
if output.exists():sys.exit()
scratch=here/'work'/tag
scratch.mkdir(exist_ok=True,parents=True)
workers=int(os.environ.get('JOBS','9'))
ntrain=96
t0=time.monotonic()
def log(*s):print(tag,round(time.monotonic()-t0,1),*s,flush=True)
def atomic(name,**data):
 tmp=name.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,**data)
 tmp.replace(name)
def training(i):
 a.sz=N
 d=a.fields(i,True)
 w,e,v,_=series.ev(d,ev.b)
 x=d['x'];h=a.m.w[:N]*x+a.m.sa[:N]*np.einsum('bij,bj->bi',d['z'],v)
 return x,h,e,w
def solve(S,H,n):
 D=np.diag(S)**-.5
 d,W=la.eigh(S*D*D[:,None],driver='evr')
 ix=d>1e-9*d[-1]
 W=W[:,ix]*D[:,None]/np.sqrt(d[ix])
 E,U=la.eig(W.T@H@W,overwrite_a=True)
 X=[]
 for j in np.argsort(E.real):
  if E[j].imag<0:continue
  X.append(U[:,j].real)
  if E[j].imag>0:X.append(U[:,j].imag)
  if len(X)>=n:break
 vals=E[np.argsort(E.real)[:n]]
 log('fit',len(d),ix.sum(),vals)
 return W@np.array(X[:n]).T
def sptrain(k):
 p=plans[k];m=2*p.J+1
 S,H=np.zeros((2,p.n,p.n))
 for batch in train:
  x,h,e,w=batch
  f,r=poly.vals(p,x,h,e)
  F=f.T*np.repeat(w/m,m);S+=F@f;H+=F@r
 return k,solve(S,H,2+(k=='00'))
def sproj(k,x,h,e,V,w):
 p=plans[k];m=2*p.J+1
 f,r=poly.vals(p,x,h,e)
 u=f@U[k];v=r@U[k]
 W=u.T*np.repeat(w/m,m)
 return np.stack([W@u,W@v,(W*np.repeat(V,m))@u])
def sample(i):
 r=i%2;j=i//2
 name=scratch/f'{i}.npz'
 if name.exists():return
 if tag=='s300' and j<64 and (here.parent/'ladder/data'/f'val{128+i}.npz').exists():
  with np.load(here.parent/'ladder/data'/f'val{128+i}.npz') as z:
   x,h,e,V,w=[z[k] for k in ('x','h','e','V','w')]
   e=e+hm.dm*V
 else:
  seed=g.key(tag,r,1,j)
  x,ll,_=g.measure(np.random.default_rng(seed),scales[r],False)
  assert hashlib.sha256(x.tobytes()).hexdigest()==dat['obs_digest'][r,j]
  u,e,z=hm.evalx(x)
  w=np.exp(ll-2*u)
  x,h,e,V,w=simulate.record(x,e,z,w)
 assert np.isclose(w.sum(),dat['obs_w'][r,j],rtol=1e-8,atol=1e-13)
 assert np.isclose(w@e,dat['obs_ew'][r,j],rtol=1e-8,atol=1e-11),(w@e,dat['obs_ew'][r,j])
 d={k:project(k,x,h,e,V,w) for k in keys}
 assert all(np.isfinite(v).all() for v in d.values())
 atomic(name,**d)
g.setup(tag)
dat=dict(np.load('samples/'+tag+'.npz'));scales=[dat['d'][j,g.ix] for j in range(2)]
m=a.m
if sphere:
 N=169
 keys=['00','01','11','20']
 poly.sd=np.sqrt(.5/m.a[:N]);poly.lap=m.A[:N]/poly.sd**2
 plans={k:poly.Plan(*map(int,k),17) for k in keys}
 project=sproj
 fit=sptrain
else:
 from tgrade import setup,train_one,apply
 N=a.sz
 keys=['00','01']
 setup(m,N)
 project=lambda k,*fields:apply(k,U[k],*fields)
 def fit(k):return k,train_one(k,train,solve)
a.sz=N
if not maps.exists():
 if tag=='s300' and (here.parent/'ladder/out/fit00.npz').exists():
  U={k:np.load(here.parent/'ladder/out'/f'fit{k}.npz')['f'+str(17 if k=='01' else 16)][:,:2+(k=='00')] for k in keys}
  # Match the K=17 subset to the cached scan's ordering by shell and multiplicity.
  # No states outside K=17 are evaluated.
  def indices(modes):
   count={};out={}
   for i,v in enumerate(modes):
    n=count.get(v,0);out[v,n]=i;count[v]=n+1
   return out
  for k in keys:
   assert U[k].shape[0]==plans[k].n
   loc=indices(plans[k].modes)
   original=indices(poly.Plan(*map(int,k),21).modes[:len(loc)])
   assert loc.keys()==original.keys()
   U[k]=U[k][[original[v] for v in loc]]
 else:
  with mp.Pool(workers) as pool:
   train=pool.map(training,range(ntrain),chunksize=1)
  log('training fields ready')
  with mp.Pool(len(keys)) as pool:U=dict(pool.map(fit,keys))
  del train
 atomic(maps,**U)
U=dict(np.load(maps));log('directions ready')
count=2*g.batches(tag)
with mp.Pool(workers) as pool:
 for n,_ in enumerate(pool.imap_unordered(sample,range(count)),1):
  if n%64==0 or n==1:log('measured',n,count)
arr=[dict(np.load(scratch/f'{i}.npz')) for i in range(count)]
out={k:np.stack([v[k] for v in arr]).reshape(count//2,2,*arr[0][k].shape).swapaxes(0,1) for k in keys}
atomic(output,**out)
log('complete')
