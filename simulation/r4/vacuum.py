from common import *
os.chdir(ROOT/'mf')
import calculate as a,series,highshift
from threadpoolctl import threadpool_info
t=time.time()
assert OFFSET%4==0
a.setup(TAG,L)
assert a.m.n==5329 and a.m.L==L and len(a.ts)==28
assert len(os.sched_getaffinity(0))>=JOBS and all(d['num_threads']==1 for d in threadpool_info())
log('initialized',a.R,a.m.r,a.C,highshift.shift('s',a.R,L),a.m.flow.n,JOBS)
save(ROOT/'maps/modes.npz',r=a.m.r,planar=.2188+.147/16,wick=a.C,delta=highshift.shift('s',a.R,L),F=a.m.F,omega=a.m.w,A=a.m.A,alpha=a.m.a,ell=a.m.l,ts=a.ts,co=a.lg.co)
path=a.of/'parent.npy'
if not path.exists():
 d=a.sample(OFFSET,32,JOBS,False)
 u,change,grad=a.optim(d,a.initfit(d))
 w,e,v,y=a.ev(d,u)
 log('parent',u,grad,'E',w@e/w.sum(),'ESS',w.sum()**2/(w@w),'change',change,min(y),max(y))
 assert np.isfinite(u).all()
 np.save(path,u)
 del d
u=np.load(path);a.correction(u)
if not (a.of/'new.npz').exists():
 d=a.sample(OFFSET,32,JOBS,True)
 b,change,grad=a.optim(d,np.r_[u,0.])
 w,e,v,y=a.ev(d,b)
 log('final',b,grad,'E',w@e/w.sum(),'ESS',w.sum()**2/(w@w),'change',change,min(y),max(y))
 assert np.isfinite(b).all() and len(b)==13
 save(a.of/'new.npz',parent=u,b=b,n=32,L=L)
 a.cache(d,a.of/'train.npz',b)
dat('logs/vacuum_time.json',dict(start=t,end=time.time(),workers=JOBS))
log('done',time.time()-t)
