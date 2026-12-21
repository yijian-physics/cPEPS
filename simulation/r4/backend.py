from common import *
import calculate as a, hmass as hm, evaluate67 as ev, series, simulate, generate as g
def init():
 os.chdir(ROOT/'mf')
 # Only the field sampler is needed. Skip the K=13 map loader in generate.setup.
 hm.init(TAG)
 g.tag=TAG
 m=g.m=hm.m
 g.flow=m.flow
 g.n=n=m.flow.n
 g.labels,g.ix,g.deg=np.unique(m.l[:n],return_inverse=True,return_counts=True)
 g.a=np.sqrt(2*m.a[:n])
 assert (m.L,m.n,n)==(72,5329,441)
 a.sz=169
 with np.load(ROOT/'maps/modes.npz') as z:
  for k,t in zip(['r','wick','delta','F','omega','A','alpha','ell','ts','co'],[m.r,a.C,hm.dm,m.F,m.w,m.A,m.a,m.l,a.ts,a.lg.co]):
   np.testing.assert_array_equal(t,z[k])
 log('R L n driven m0 r delta',a.R,m.L,m.n,n,g.base(TAG),m.r,hm.dm)
def training(i):
 path=ROOT/'training'/f'train{i}.npz'
 if path.exists():return
 t=time.process_time()
 d=a.fields(OFFSET+i,True)
 w,e,v,_=series.ev(d,ev.b)
 x=d['x'];h=a.m.w[:169]*x+a.m.sa[:169]*np.einsum('bij,bj->bi',d['z'],v)
 assert all(np.isfinite(z).all() for z in (x,h,w,e))
 save(path,x=x,h=h,w=w,e=e,digest=digest(x),seed=train_seed(i),cpu=time.process_time()-t,wall_end=time.time())
def pilot(arg):
 r,j=arg
 path=ROOT/'samples'/f'pilot{r}_{j:03}.npz'
 if path.exists():return
 t=time.process_time()
 sk=seed(r,0,j)
 x,ll,err=g.pilot(np.random.default_rng(sk),j)
 assert err<1e-8
 u,e,z=hm.evalx(x)
 w=np.exp(ll-2*u)
 shell=np.bincount(g.ix,weights=w@(2*g.m.a[:g.n]*x[:,:g.n]**2))/g.deg
 assert np.isfinite(w).all() and w.sum()>0 and np.isfinite(shell).all()
 save(path,seed=sk,digest=digest(x),err=err,shell=shell,w=w,cpu=time.process_time()-t,wall_end=time.time())
def scales():
 for r in range(2):
  acc=np.zeros(len(g.deg));sw=sw2=0.
  for j in range(64):
   with np.load(ROOT/'samples'/f'pilot{r}_{j:03}.npz') as f:
    w=f['w'];acc+=f['shell'];sw+=w.sum();sw2+=w@w
  var=acc/sw;d=np.maximum(1.,var)**.25
  log('pilot',TAG,r,sw**2/sw2,d)
  save(ROOT/'maps'/f'pilot_{r}.npz',labels=g.labels,deg=g.deg,d=d,var=var,sw=sw,sw2=sw2)
def one(arg):
 index,i=arg
 if index==0:training(i)
 else:pilot((i%2,i//2))
 return index,i
if __name__=='__main__':
 t=time.time();init()
 tasks=[(0,i) for i in range(96)]+[(1,i) for i in range(128)]
 with mp.get_context('fork').Pool(JOBS) as pool:
  for j,(index,i) in enumerate(pool.imap_unordered(one,tasks),1):
   if j==1 or j%8==0:log('completed',j,'of',len(tasks),'last type, id',index,i,'elapsed',time.time()-t)
 with np.load('output/s400/train.npz') as df:
  for i in range(32):
   with np.load(ROOT/'training'/f'train{i}.npz') as d:
    for k in ('x','h','w','e'):
     arr=d[k][:,:100] if k in ('x','h') else d[k]
     np.testing.assert_allclose(df[k][128*i:128*i+128],arr,rtol=1e-8,atol=1e-10)
 scales()
 dat('logs/prep_time.json',dict(start=t,end=time.time(),workers=JOBS))
 log('done',time.time()-t)
