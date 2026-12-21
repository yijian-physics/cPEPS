"""Additional sphere ensembles. Run from the directory containing this file."""
import os,sys,time,hashlib,resource
from pathlib import Path
here=Path(__file__).resolve().parent
src=Path(os.getenv('VAL_SRC',here.parents[1]/'work/val')).resolve()
sys.path.insert(0,str(src/'next'))
from front import sg,core,write,load,np,rat,Nested,de
from drawenergy import state,set_theta
from scipy.optimize import minimize
import precision
data=here/'data'
def base(i):
 if i==275:
  return {k:np.mean([base(n)[k] for n in (250,300)],0) for k in ('theta','t')}
 b=load(here/f'training/p{i}_{int(.12*i)}.json')['trial']['more'];assert b['valid']
 return b
def st0(i):
 return set_theta(state(i/100,int(.12*i)),list(base(i)['theta']))
def folder(i):
 f=Path(os.environ.get('CACHE_'+str(i),'/tmp/ctns_new' if i!=300 else str(here/'scratchcache')))
 f.mkdir(exist_ok=True,parents=True);return f
def path(i,j):return folder(i)/f'z{i}_{j}.npy'
def draw(i,j):
 st=st0(i);K=core.kernel(st);m=K.m;t=m.frozen_theta.copy()
 sg.SeparableField=lambda m:K.sf
 act=sg.BinaryAction(m,t)
 z=np.random.default_rng(94).normal(size=(2,2,2,m.n))
 v,d=act(z,t);a,b=m.action_and_grad_z(z,t)
 np.testing.assert_allclose(v,a,atol=2.e-10);np.testing.assert_allclose(d,b,atol=2.e-10)
 m.action_and_grad_z=act
 seed=143250000+i*10+j
 n=3072 if j==0 else 4096
 sim=sg.PersistentHMC(m,t,chains=4,seed=seed)
 print('start',i,j,n,flush=True)
 rec=sim.sample(draws=n,burn=384,adapt=192)
 p=path(i,j);np.save(p,rec['z'])
 with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 write(data/f'draw{i}_{j}.json',dict(R=i/100,L=int(.12*i),seed=seed,n=n,sha256=sha,info=rec['diagnostics']))
 print('done',i,j,rec['diagnostics']['wall_seconds'],flush=True)
if __name__=='__main__' and sys.argv[1]=='draw':draw(*map(int,sys.argv[2:]))

def sample(i,j):
 f=path(i,j)
 with f.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==load(data/f'draw{i}_{j}.json')['sha256']
 return np.load(f,mmap_mode='r').reshape(-1,2,2,(int(.12*i)+1)**2)
def train(i):
 start=time.monotonic()
 z=sample(i,0)
 st=st0(i);R=i/100;L=int(.12*i);m=.391+.153/R**2;K=core.kernel(st);g=f"s{i}"
 c=Nested(R,L,z,st=st,batch=16,expanded=False)
 dm=float(m-c.m0)
 print('cache',g,dm,time.monotonic()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
 x=np.r_[np.zeros(8),base(i)["t"][8:]]
 B=rat.train(c,x,ridge=.004)

 reg=np.r_[rat.regular(c),np.full(3,.004*(c.R/2.)**2)]
 def fg(t,o=144):return rat.grad_chunk(c,B,t,dm,o=o)[:2]
 e,u=fg(x);h=.0001
 eye=h*np.eye(11)
 H=np.stack([(fg(x+v)[1]-u)/h for v in eye]);H=(H+H.T)*.5
 fd=max(abs((fg(x+v)[0]-fg(x-v)[0])/(2*h)-u[j]) for j,v in enumerate(eye))
 trials=[]
 for fac in [.65,1.20,2.4,4.8,9.6]:
  penalty=reg*fac;D=de.precond(H,penalty,11)
  def opt(uu):
   t=x+D@uu;dt=t-x
   if max(abs(t[:8]))>.92 or max(abs(t[8:]))>2.:return e+.5*np.sum(uu**2)+1.,uu
   a,b=fg(t)
   return a+.5*dt@(penalty*dt),D.T@(b+penalty*dt)
  res=minimize(opt,np.zeros(11),method='BFGS',jac=True,options=dict(gtol=1.8e-6,maxiter=44))
  t=x+D@res.x
  E,G,v=rat.grad_chunk(c,B,t,dm,o=192)[:3]
  grad=max(abs(D.T@(G+penalty*(t-x))))
  gh=abs(fg(t,256)[0]-E)
  v/=v[0];ess=rat.support(c,t,v,192)
  ok=bool(grad<1e-4 and gh<1e-6 and fd<1.e-5 and ess[0]>.65 and ess[1]>.50 and max(abs(t[:8]))<.91 and max(abs(t[8:]))<1.99)
  trials.append(dict(fac=fac,grad=grad,gh=gh,fd=fd,ess=ess,energy=E,valid=ok))
  print('trained',g,fac,ok,grad,gh,fd,ess,e,E,time.monotonic()-start,flush=True)
  if ok:break
 assert ok,trials
 r=dict(geometry=g,R=R,L=L,m=m,dm=dm,normal_mass=K.m.p.r+dm,t=t,theta=c.params(t)[1],src=v,x=x,reg=penalty,initial=e,energy=E,grad=grad,gh=gh,fd=fd,ess=ess,trials=trials)
 write(data/f'{g}_fit.tmp',r);(data/f'{g}_fit.tmp').replace(data/f'{g}_fit.json')

if __name__=='__main__' and sys.argv[1]=='train':train(int(sys.argv[2]))
def spec(i,z,o=192):
 d=load(data/f's{i}_fit.json')
 return precision.Controlled(i,d['t'],d['dm'],z,order=o,limit=43,st=st0(i))
def control(i):
 z=sample(i,0);s=spec(i,z)
 beta=precision.fit(s,z)
 np.save(folder(i)/f'beta{i}.npy',beta)
 d=load(data/f's{i}_fit.json')
 write(data/f'meta{i}.json',dict(channels=s.a.channels,pairs=s.a.pairs,m=d['m'],dm=d['dm'],R=i/100,L=s.c.L,frequency=s.c.p,limit=43,step=256))
 print('control',i,beta.shape,flush=True)
def project(i,j):
 from odd_measure import observ
 z=sample(i,j);s=spec(i,z);s.retain=True
 beta=np.load(folder(i)/f'beta{i}.npy',mmap_mode='r')
 arr=[];od=[];checks=[]
 step=int(os.environ.get('SUB_BATCH',256));assert 256%step==0
 for k in range(0,len(z),step):
  w=z[k:k+step];a=s.integrate(w)[:,[0,2,4]]
  W,ctr=s.kept
  B=observ(s,None,WN=(W,s.aux[2]['N']))
  F=s.features(W,ctr).mean(0)
  if not k:
   q=spec(i,z,256)
   gh=np.max(abs(q.integrate(w)[:,[0,2,4]]-a))
   ghz=np.max(abs(observ(q,w)-B))
   print('quadrature',gh,ghz,flush=True)
   assert max(gh,ghz)<1e-6
   del q
  arr.append(a-(F@beta).reshape(a.shape));od.append(B)
  if (k+step)%4096==0:print('measured',i,j,k+step,flush=True)
 if step!=256:
  def average(x):return np.array(x).reshape(-1,256//step,*x[0].shape).mean(1)
  arr,od=average(arr),average(od)
 np.savez_compressed(folder(i)/f'spec{i}_{j}.npz',mat=arr,A=od,gh=gh,ghz=ghz)
 print('done',i,j,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='control':control(int(sys.argv[2]))
 if sys.argv[1]=='project':project(*map(int,sys.argv[2:]))
