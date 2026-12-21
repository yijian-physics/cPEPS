"""Confirmation. Freeze paths and regressions before readout."""
from path import *
from evaluate import rh
results=here/'results'
def readpath(R,L):
 return load(results/f'path{R}_{L}.json')
def beta(arg):
 R,L=arg
 c=development(R,L)
 fit=readpath(R,L)
 B=train(c,np.array(fit['t0']))
 np.save(results/f'B{R}_{L}.npy',B)
def sign():
 with ProcessPoolExecutor(4) as ex:list(ex.map(beta,sets))
 paths=[*results.glob('path*.json'),*results.glob('B*.npy'),here/'PROTOCOL.md',here/'engine.py',here/'core.py',here/'path.py',here/'validate.py']
 write(here/'FROZEN.json',{str(p.relative_to(here)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
def readB(R,L):
 rec=load(here/'FROZEN.json')
 for key in [f'results/B{R}_{L}.npy',f'results/path{R}_{L}.json','PROTOCOL.md']:
  if hashlib.sha256((here/key).read_bytes()).hexdigest()!=rec[key]:raise ValueError(key)
 return np.load(results/f'B{R}_{L}.npy')
def held(R,L):
 return get(R,L,'c' if R==6 else 'b')
def en(x,d,c):
 N=c@x[:,0]@c
 H=c@(x[:,1]+.5*d*x[:,4])@c
 return (H-N*H.mean()/N.mean())/N.mean()
def check_rhat(m,r,z,d,R):
 e,V=calc(m,d)
 eta=V[:,0]
 x=eta@r@eta
 s=((r[:,1]+.5*d*r[:,4]-e[0]*r[:,0])@eta)@V[:,1:]/(e[0]-e[1:])
 y=eta@m@eta
 l=np.arange(5)
 a=(2*l+1)*np.sqrt(1+l*(l+1)/(4*R)**2)
 dy=x-x[:,:1]*y+s@(2*(m@eta@V[:,1:]).T)
 dd=-np.diff(dy[:,5:10]/a,axis=1)
 dx=dd[:,1]-Xstar*dd[:,0]
 v=meas(m,R,d)[0]
 dq=dy[:,13]-dy[:,14]-v[3]*(dy[:,12]-2*y[11]*dy[:,11]-dy[:,13])
 u=2*y[3]*dy[:,2]/(3*y[2]**3)-dy[:,3]/(3*y[2]**2)
 return dict(X=rh(dx.reshape(-1,4)),composite=rh(dq.reshape(-1,4)),binder=rh(u.reshape(-1,4)),energy=rh(z.reshape(-1,4)))
def blocks(c,B,t,o=192,detail=False):
 q=[];base=[];bound=0.
 for i in range(0,c.n,256):
  r,f,w=c.rows(t,o,7,slice(i,i+256))
  x=correct(r,f,B)
  bound=max(bound,w)
  if detail:base.append(r);q.append(x)
  else:q.append(x.mean(0))
 if detail:return np.concatenate(q),np.concatenate(base),bound
 return np.stack(q),bound
def means(x):return x.reshape(-1,256,*x.shape[1:]).mean(1)
def validate(arg):
 R,L=arg;tic=time.process_time()
 fit=readpath(R,L);B=readB(R,L);c=held(R,L)
 T={k:np.array(fit[k]) for k in ['ref','center','t0']}
 for j,v in fit['paths'].items():T[j]=np.array(v['t'])
 data={}; checks={}; energies=[];D=fit['matched_dm']
 for label,t in T.items():
  if label in ['ref','center']:
   x,y,bound=blocks(c,B,t,detail=True)
   data[label]=means(x)
   data['raw'+label]=means(y)
   name='base' if label=='ref' else label
   v=np.array(fit['candidates'][name]['at_reference'])
   energies.append(en(x,0.,v))
   tmp={'ref_ess':support(c,t,v),'match_ess':support(c,t,np.array(fit['candidates'][name]['at_match']))}
   if label=='center':
    M=x.mean(0)
    dm,obs,src=root(M,R)
    tmp.update(rhat=check_rhat(M,x,energies[1]-energies[0],dm,R),matched_ess=support(c,t,src),source_condition=np.linalg.cond(M[0]),lowest_overlap=np.linalg.eigvalsh(M[0])[0],matched_source=src)
    print('central',R,L,'m',round(dm+c.m0,6),'U,Q,C',obs[2:5],'ess',tmp['matched_ess'][:2],tmp['rhat'],flush=True)
   del x,y
  else:
   data[label],bound=blocks(c,B,t)
   tmp={}
   if label!='t0':tmp['endpoint_ess']=support(c,t,np.array(fit['paths'][label]['source']))
  tmp['boundary']=bound
  if label!='t0':
   m,b=blocks(c,B,t,o=256)
   tmp['max_scaled_gh_error']=np.max(abs(m-data[label])/(1+abs(m)))
   tmp['boundary256']=b
   data[label+'q']=m
  checks[label]=tmp
 # First-order mass directions with alternative damping strengths.
 for j,f in enumerate((.25,1.,4.)):
  for sign in (-1,1):
   t=T['center']+sign*.5*fit['h']*np.array(fit['tangents'][j])
   data[f's{j}_{sign}']=blocks(c,B,t)[0]
 # Retain gradient matrices for independent stationarity checks.
 for i in range(8):
  u=np.eye(8)[i]*5.e-5
  def eins(d):return blocks(c,B,T['center']+d)[0][:,[0,1,4]]
  data[f'g{i}']=(eins(u)-eins(-u))/1.e-4
 np.savez_compressed(results/f'blocks{R}_{L}.npz',**data)
 write(results/f'checks{R}_{L}.json',dict(checks=checks,n=c.n,meta=c.meta,cpu=time.process_time()-tic))
 print('complete',R,L,time.process_time()-tic,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='freeze':sign()
 else:
  with ProcessPoolExecutor(4) as ex:list(ex.map(validate,[(R,L) for R,L in sets if str(R) in sys.argv[1:]]))
