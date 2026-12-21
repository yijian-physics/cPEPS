"""A second variational step on the frozen physical mass trajectory."""
from sample import *
sys.path.insert(0,str(basepath.parent/'small/enlarge'))
import rational as rat
from rational import train,chunks,meas,regular,support,grad_chunk, Nested
from scipy.optimize import minimize
from copy import deepcopy
import gc
params=basepath/'trained'
def shift(c,z,ds):
 if not ds:return c
 st=deepcopy(c.st);st['theta'][11]+=ds;st['theta'][12]-=ds
 t=Nested(c.R,c.L,z[:1],st=st,batch=1)
 a=c.K.ev.axis;b=t.K.ev.axis
 rot=np.array([a,[-a[1],a[0]]]).T@np.array([b,[-b[1],b[0]]])
 raw=z.copy();raw[:,0,:,0]=z[:,0,:,0]@rot
 q=Nested(c.R,c.L,raw,st=st,batch=20)
 for o,p in [(144,7),(192,7),(256,7),(192,9)]:
  q.quads[o,p]=q.quad(o,p)[:-1]+(c.quad(o,p)[-1],)
 return q
def key(i,l):return str(i)+'_'+str(l)
def hessian(c,B,d):
 eps=.000125
 z=np.zeros(11)
 e0,g0=grad_chunk(c,B,z,d,o=144)[:2]
 u=np.stack([(grad_chunk(c,B,h,d,o=144)[1]-g0)/eps for h in np.eye(11)*eps])
 return (u+u.T)*.5
def energy(c,B,t,dm,o=144):return grad_chunk(c,B,t,dm,o=o)[:2]
def precond(H,reg,n):
 r=np.sqrt(reg[:n]);w,V=np.linalg.eigh(H[:n,:n]/np.outer(r,r))
 S=V/(r[:,None]*np.sqrt(np.maximum(.45,1+w)))
 return np.vstack([S,np.zeros((11-n,n))])
def record(c,B,t,d):
 M=chunks(c,B,t).mean(0)
 y,v=meas(M,c.R,d);eff=support(c,t,v,192)
 return dict(t=t,theta=c.params(t)[1],extra=t[8:]*rat.scale_extra,src=v,y=y,ess=eff,dm=d)
def solve(c,B,d,reg,H,n=11,ini=None):
 D=precond(H,reg,n)
 start=np.zeros(11) if ini is None else np.array(ini)
 e0=energy(c,B,start,d)[0]
 def f(u):
  t=start+D@u
  try:
   if max(abs(t[:8]))>.92 or max(abs(t[8:]))>2.0:raise ValueError
   e,g=energy(c,B,t,d)
   if not np.isfinite(e) or e<e0-.3:raise ValueError
   return e+.5*(t*reg)@t,D.T@(g+reg*t)
  except (ValueError,np.linalg.LinAlgError):return e0+2.,np.zeros(n)
 opt=minimize(f,np.zeros(n),method='BFGS',jac=True,options=dict(gtol=2.e-6,maxiter=21))
 t=start+D@opt.x;a=record(c,B,t,d)
 e,g=energy(c,B,t,d,192)
 ge=max(abs(D.T@(g+t*reg)))
 assert abs(a['y'][0]-e)<2.e-9
 valid=bool(ge<1.e-4 and a['ess'][0]>.65 and a['ess'][1]>.5 and max(abs(t[:8]))<.91 and max(abs(t[8:]))<1.99)
 a.update(grad=ge,raw=g,valid=valid,cost=opt.fun,n=opt.nfev)
 return a
def fit_one(i,l):
 tic=time.monotonic()
 k=key(i,l);z=readz('a'+str(i),l)
 c=Nested(i/100,l,z,st=build(i,l),batch=20)
 d=law(i)-c.m0;t=np.zeros(11)
 B=train(c,t)
 H=hessian(c,B,d);R=np.r_[regular(c),np.full(3,.004*(c.R/2.)**2)]
 eig=np.linalg.eigvalsh(H/np.sqrt(np.outer(R,R)))
 print('start',k,'min',eig[:4].round(4),time.monotonic()-tic,flush=True)
 out=dict(i=i,l=l,m=law(i),dm=d,H=H,reg=R,eig=eig,trial=dict(start=record(c,B,t,d)))
 for name,n,a,ds in [('eight',8,.30,0.),('more',11,.30,0.),('light',11,.08,0.),('pole',11,.30,.12)]:
  cc=shift(c,z,ds);reg=a*R
  res=solve(cc,B,d,reg,H,n)
  res.update(delta=ds,dim=n,factor=a)
  if res['valid'] and (name in ['more','eight','pole'] or l==12*i/100):
   res['stencil']={str(j):solve(cc,B,d+j*.01,reg,H,n,res['t']) for j in [-1,1]}
  out['trial'][name]=res
  print(k,name,'ok',res['valid'],res['n'],'stat',np.round(res['y'][:4],6),'ess',round(res['ess'][0],3),'tmax',np.max(abs(res['t'])).round(4),'grad',round(res['grad'],6), 'sec',round(time.monotonic()-tic,1),flush=True)
  del cc
 np.save(params/f'b{k}.npy',B)
 write(params/f'p{k}.json',out)
 del c;gc.collect()
def go(s):
 i,l=map(int,s.split('_'));fit_one(i,l)
if __name__=='__main__':
 jobs=[k for arg in sys.argv[1:] for k in ([arg] if '_' in arg else [key(int(arg),l) for l in levels(int(arg))]) if not (params/f'p{k}.json').exists()]
 with ProcessPoolExecutor(int(os.getenv('WORKERS',3))) as p:list(p.map(go,jobs))
