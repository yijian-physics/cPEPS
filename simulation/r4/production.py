from common import *
from backend import init,hm,a,g,simulate
from select_r4 import initpoly,archived,poly
import resource
def sample(i):
 r=i%2;j=i//2
 path=ROOT/'samples'/f'meas{r}_{j:05}.npz'
 if path.exists():return
 sk=seed(r,1,j)
 t0=time.time()
 t=time.process_time()
 x,ll,err=g.measure(np.random.default_rng(sk),scales[r],j%64==0)
 assert err<1e-8
 field_hash=digest(x)
 t1=time.process_time()
 u,e,z=hm.evalx(x)
 w=np.exp(ll-2*u)
 assert np.isfinite(w).all() and w.sum()>0
 x,h,e,V,w=simulate.record(x,e,z,w)
 t2=time.process_time()
 d={k:sproj(k,x,h,e,V,w) for k in KEYS}
 assert all(np.isfinite(v).all() for v in d.values())
 save(path,**d,w=w,seed=sk,digest=field_hash,err=err,ew=w@e,wall_start=t0,wall_end=time.time(),timing=[t1-t,t2-t1,time.process_time()-t2],rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 t=time.time()
 limit=int(sys.argv[1]) if len(sys.argv)>1 else 131072
 assert limit%1024==0
 init();initpoly()
 scales=[np.load(ROOT/'maps'/f'pilot_{r}.npz')['d'][g.ix] for r in range(2)]
 plans={k:poly.Plan(*map(int,k),21) for k in KEYS}
 U={}
 for k,p in plans.items():
  with np.load(ROOT/'maps'/f'Kfit{k}.npz') as z:
   np.testing.assert_array_equal(p.cost,z['cost'])
   U[k]=np.hstack([np.pad(z[f'U{K}'],((0,p.n-len(z[f'U{K}'])),(0,0))) for K in KLIST])
 # One call per sector for the three concatenated maps, as in the grade scan.
 sproj=archived('sproj',dict(np=np,plans=plans,poly=poly,U=U))
 n=limit//128
 log('production start',JOBS,n)
 with mp.get_context('fork').Pool(JOBS) as pool:
  for i,_ in enumerate(pool.imap_unordered(sample,range(n),chunksize=1),1):
   if i in (1,9) or i%32==0 or i==n:log('completed',i,n,'batches',round(time.time()-t,2))
 dat('logs/production_'+str(limit)+'.json',dict(start=t,end=time.time(),workers=JOBS))
 log('done',time.time()-t)
