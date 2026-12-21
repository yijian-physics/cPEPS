from params import *
import calculate as a, series,evaluate67 as ev,hmass as hm,simulate,generate as g
from threadpoolctl import threadpool_info
import highshift
t=time.time()
def init():
 global m
 model()
 m=a.m
 hm.m=ev.m=g.m=m
 g.tag=TAG;ev.geo='t'
 ev.of=a.of
 g.flow=a.flat.mt.b.flow
 g.n=n=g.flow.n
 hm.dm=highshift.shift('t',m.R,m.W)
 g.labels,g.ix,g.deg=np.unique(m.n2[:n],return_inverse=True,return_counts=True)
 g.a=np.sqrt(2*m.a[:n])
 if TAG=='t200':
  np.testing.assert_array_equal(a.flat.mt.b.which[:n],np.arange(n))
  np.testing.assert_allclose(m.a[:n],g.flow.m.a[:n])
 assert n==len(m.n2[m.n2<=2*round(2*RAD)**2]) and all(t['num_threads']==1 for t in threadpool_info())
 assert len(os.sched_getaffinity(0))>=JOBS
 save(root/'maps/model.npz',m=M,mse=Mse,R=m.R,b=np.sqrt(m.area),dr=m.dr,r=m.r,delta=hm.dm,W=m.W,n=m.n,sz=a.sz,driven=n,ts=a.ts,trainseeds=[trseed(i) for i in range(96)],wick=m.C)
def fit():
 if not (a.of/'parent.npy').exists():
  d=a.sample(TRAINOFF,NV,JOBS,False)
  par,change,grad=a.optim(d,a.initfit(d))
  w,e,v,y=series.ev(d,par)
  assert np.isfinite(par).all()
  log('parent',par,'change',change,'grad',grad,'ess',w.sum()**2/(w@w),'energy',w@e/w.sum())
  np.save(a.of/'parent.npy',par)
  del d
 par=ev.par=np.load(a.of/'parent.npy')
 a.correction(par)
 if not (a.of/'new.npz').exists():
  d=a.sample(TRAINOFF,NV,JOBS,True)
  b,change,grad=a.optim(d,np.r_[par,0.])
  w,e,v,y=series.ev(d,b)
  assert np.isfinite(b).all()
  log('joint',b,'change',change,'grad',grad,'ess',w.sum()**2/(w@w),'energy',w@e/w.sum())
  a.cache(d,a.of/'train.npz',b)
  save(a.of/'new.npz',b=b,parent=par,n=NV,L=m.W,m=M,r=m.r)
 ev.b=np.load(a.of/'new.npz')['b']
def batch(item):
 stage,i=item;r=i%2;j=i//2
 path=root/'fields'/f'{stage}_{i:04}.npz'
 if path.exists():return
 start=time.process_time()
 if stage=='tr':
  d=a.fields(TRAINOFF+i,True);w,e,v,_=series.ev(d,ev.b)
  x=d['x'];h=m.w[:a.sz]*x+m.sa[:a.sz]*np.einsum('bij,bj->bi',d['z'],v)
  sk=trseed(i);err=0.
  data=dict(x=x,h=h,e=e);sha=digest(x)
 else:
  sk=key(r,int(stage=='prod'),j)
  rng=np.random.default_rng(sk)
  x,ll,err=g.pilot(rng,j) if stage=='pilot' else g.measure(rng,width[r],j%64==0)
  sha=digest(x)
  u,e,z=hm.evalx(x)
  w=np.exp(ll-2*u)
  if stage=='pilot':
   data=dict(shell=np.bincount(g.ix,weights=w@(2*m.a[:g.n]*x[:,:g.n]**2))/g.deg)
  else:
   xx,h,e,V,w=simulate.record(x,e,z,w)
   data=dict(x=xx,h=h,e=e,V=V)
 assert np.isfinite(w).all() and w.sum()>0 and err<1e-8 and all(np.isfinite(t).all() for t in data.values())
 save(path,w=w,seed=sk,sha=sha,err=err,cpu=time.process_time()-start,**data)
if __name__=='__main__':
 log('field workers',JOBS); init(); fit()
 log('vacuum complete elapsed',time.time()-t)
 for stage,n in [('tr',96),('pilot',128),('prod',512)]:
  with mp.get_context('fork').Pool(JOBS) as pool:
   for cnt,_ in enumerate(pool.imap_unordered(batch,[(stage,i) for i in range(n)]),1):
    if cnt%32==0 or cnt==1:log(stage,cnt,n,'elapsed',time.time()-t)
  if stage=='tr':
   with np.load(a.of/'train.npz') as cache:
    for i in range(NV):
     with np.load(root/'fields'/f'tr_{i:04}.npz') as d:
      for k in ['x','h','e','w']:np.testing.assert_allclose(cache[k][i*128:i*128+128],d[k],atol=1e-11,rtol=1e-10)
  elif stage=='pilot':
   width=[]
   for r in (0,1):
    acc=np.zeros(len(g.labels));sw=sw2=0.
    for j in range(64):
     with np.load(root/'fields'/f'pilot_{2*j+r:04}.npz') as z:
      w=z['w'];sw+=w.sum();sw2+=w@w;acc+=z['shell']
    var=acc/sw;d=np.maximum(1.,var)**.25
    width.append(d[g.ix])
    log('PILOT',r,'ess',sw**2/sw2,'widths',d)
    save(root/'maps'/f'pilot{r}.npz',d=d,var=var,sw=sw,sw2=sw2,n2=g.labels,deg=g.deg)
 log('fields done',time.time()-t)
