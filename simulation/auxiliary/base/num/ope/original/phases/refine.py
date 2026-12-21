"""Further energy relaxation using the first run as development data."""
from validate import *
final=here/'refined'
final.mkdir(exist_ok=True)
def pool(c,d):
 c.arr={k:np.concatenate([v,d.arr[k]]) for k,v in c.arr.items()}
 c.n+=d.n
 c.quads={}
 return c
def full(R,L):return pool(development(R,L),held(R,L))
def fpath(R,L):return final/f'p{R}_{L}.json'
def search(arg):
 R,L=arg;tic=time.process_time()
 c=full(R,L)
 old=readpath(R,L)
 anchor=np.array(old['center'])
 B=train(c,anchor)
 np.save(final/f'B{R}_{L}.npy',B)
 M,dm,y,u=prof(c,B,anchor,o=192)
 reg=regular(c)*(.65 if R!=6 else 2.5)
 # Limit amplitude of quartic/tensor drift in noisy nearly flat directions.
 P=hess(c,B,anchor,dm,o=144)
 w=np.linalg.eigvalsh(P/np.sqrt(reg[:,None]*reg))
 reg*=max(1.,-2*w[0])
 def solve(t,mm):
  A=P+np.diag(reg)
  scale=np.linalg.inv(np.linalg.cholesky(A)).T
  def q(u):
   y=t+scale@u
   try:
    e,g,v,d=fast(c,B,y,mm,144)
    if e<e0-.5 or not np.isfinite(e):raise ValueError
    return e+.5*(reg*(y-anchor))@(y-anchor),scale.T@(g+reg*(y-anchor))
   except (ValueError,np.linalg.LinAlgError):
    return e0+10,np.zeros(8)
  e0=fast(c,B,t,mm,144,grad=False)[0]
  rr=minimize(q,np.zeros(8),method='BFGS',jac=True,options=dict(gtol=2.e-6,maxiter=18))
  y=t+scale@rr.x
  v=fast(c,B,y,mm,144,grad=False)[1]
  return y,dict(jac=rr.jac,n=rr.nfev,ess=support(c,y,v))
 t=anchor.copy()
 hist=[];md=dm
 for i in range(9):
  y,f=solve(t,dm)
  try:
   if f['ess'][0]<.56 or np.max(abs(y[:5]-anchor[:5]))>.2 or np.max(abs(y[5:]-anchor[5:]))>.40:raise ValueError('outside local region')
   m=fast(c,B,y,dm,144)
   if np.linalg.norm(f['jac'])>.01:raise ValueError('solver')
   M,mm,v,_=prof(c,B,y,o=192)
   if abs(mm-md)>.055:raise ValueError('large thermal shift')
  except (ValueError,np.linalg.LinAlgError) as e:
   hist.append(dict(error=str(e),dm=dm,fit=f))
   reg*=2;t=anchor.copy();dm=md;continue
  hist.append(dict(dm=dm,next_dm=mm,t=y,fit=f,gradient=m[1],E=m[0]))
  t=y;change=mm-dm;dm=mm
  if abs(change)<.00004:break
 if 'error' in hist[-1]:
  t=anchor.copy();dm=md
 H=hess(c,B,t,dm,o=144)
 D=(fast(c,B,t,dm+.0004,144)[1]-fast(c,B,t,dm-.0004,144)[1])/.0008
 w,V=np.linalg.eigh(H/np.sqrt(reg[:,None]*reg))
 def tangent(f):return -(V/np.sqrt(reg[:,None]))@(((V.T/np.sqrt(reg))@D)/(np.maximum(w,0.)+f))
 h=.012*(3/R)**1.6
 out=dict(R=R,L=L,t0=anchor,center=t,reg=reg,H=H,D=D,initial_dm=md,theta=c.params(t)[1],m0=c.m0,matched_dm=dm,h=h,history=hist,tangents=[tangent(f) for f in (.25,1.,4.)],eig=w,ref=initial(c),paths={},candidates={})
 for name,u in [('base',initial(c)),('first',anchor),('center',t)]:
  m=chunks(c,B,u).mean(0)
  out['candidates'][name]=dict(at_reference=meas(m,R,0)[1],at_match=meas(m,R,dm)[1],energy_ref=meas(m,R,0)[0][0],energy_match=meas(m,R,dm)[0][0])
 for j in [-1,1,-.5,.5]:
  y,f=solve(t+j*h*tangent(1.),dm+j*h)
  m=chunks(c,B,y).mean(0)
  obs,v=meas(m,R,dm+j*h)
  out['paths'][str(j)]=dict(t=y,theta=c.params(y)[1],fit=f,y=obs,source=v)
 out['cpu']=time.process_time()-tic
 write(fpath(R,L),out)
 print(R,L,'m',round(dm+c.m0,6),'step',round(np.linalg.norm(t-anchor),3),'reg',round(reg[0],3),'slope',round((out['paths']['1']['y'][1]-out['paths']['-1']['y'][1])/(2*h),3),'time',round(out['cpu'],2),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as ex:list(ex.map(search,sorted(sets,key=lambda u:-u[0])))
