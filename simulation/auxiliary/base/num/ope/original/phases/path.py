"""Iterated proximal Rayleigh minimization with full source response."""
from local import *
def proposal(pair):
 R,L=pair
 tic=time.process_time()
 c=development(R,L);t0,reg=init8(R,L)
 ref=initial(c)
 B=train(c,t0)
 P=np.array(load(here/f'results/local{R}_{L}.json')['H'])
 a=reg.copy()
 # Scale the damping with volume. Retain a smaller domain on the largest sphere.
 reg=reg*(1 if R<6 else 4)
 W=np.linalg.eigvalsh(P/np.sqrt(reg[None,:]*reg[:,None]))
 A=P+np.diag(reg)
 scale=np.linalg.inv(np.linalg.cholesky(A)).T
 def solve(t,dm):
  def q(u):
   y=t+scale@u
   e,g,v,d=fast(c,B,y,dm,144)
   return e+.5*(reg*(y-t0))@(y-t0),scale.T@(g+reg*(y-t0))
  # inverse Hessian at the anchor is identity in these coordinates
  r=minimize(q,np.zeros(8),method='BFGS',jac=True,options=dict(gtol=3e-7,maxiter=22))
  tt=t+scale@r.x
  e,g,v,_=fast(c,B,tt,dm,144)
  s=support(c,tt,v)
  return tt,dict(success=bool(r.success),grad=g,jac=r.jac,n=r.nfev,support=s,e=e)
 M,dm,y,v=prof(c,B,t0)
 t=t0.copy()
 history=[]
 for i in range(8):
  tt,fit=solve(t,dm)
  try:
   M,mm,y,v=prof(c,B,tt,o=192)
   if fit['support'][0]<.59:raise ValueError('support')
  except (ValueError,np.linalg.LinAlgError):
   reg*=2
   scale=np.linalg.inv(np.linalg.cholesky(P+np.diag(reg))).T
   history.append(dict(failed='outside support or mass window',reg=reg.copy()))
   t=t0.copy();dm=prof(c,B,t)[1];continue
  history.append(dict(t=tt,dm=dm,mm=mm,fit=fit,obs=y))
  t=tt
  if abs(mm-dm)<2e-5:break
  dm=mm
 if 't' not in history[-1]:raise ValueError('no proposal')
 dm=mm
 h=.014*(3/R)**1.55
 D=(fast(c,B,t,dm+.001,144)[1]-fast(c,B,t,dm-.001,144)[1])/.002
 J=hess(c,B,t,dm,o=144)
 e,Q=np.linalg.eigh(J/np.sqrt(reg[None,:]*reg[:,None]))
 def tang(f):return -(Q/np.sqrt(reg[:,None]))@(((Q.T/np.sqrt(reg))@D)/(np.maximum(e,0.)+f))
 tangents=[tang(f) for f in [.25,1.,4.]]
 out=dict(R=R,L=L,m0=c.m0,t0=t0,center=t,theta=c.params(t)[1],ref=ref,reg=reg,history=history,matched_dm=dm,h=h,eig=e,J=J,D=D,tangents=tangents,dev_y=y,paths={},checks={},candidates={})
 for key,theta in [('base',ref),('first',t0),('center',t)]:
  M=chunks(c,B,theta,o=192).mean(0)
  out['candidates'][key]=dict(at_reference=meas(M,R,0.)[1],at_match=meas(M,R,dm)[1],energy_ref=meas(M,R,0.)[0][0],energy_match=meas(M,R,dm)[0][0])
 for j in [-1,1,-.5,.5]:
  tt,fit=solve(t+j*h*tangents[1],dm+j*h)
  M=chunks(c,B,tt,o=192).mean(0)
  y,v=meas(M,R,dm+j*h)
  out['paths'][str(j)]=dict(t=tt,theta=c.params(tt)[1],fit=fit,y=y,source=v)
 out['cpu']=time.process_time()-tic
 write(here/f'results/path{R}_{L}.json',out)
 print('path',R,L,'m',round(dm+c.m0,5),'e',out['candidates']['center']['energy_match']-out['candidates']['base']['energy_match'],'slope',[(out['paths'][str(j)]['y'][1]-out['paths'][str(-j)]['y'][1])/(2*j*h) for j in (1,.5)],'time',out['cpu'],flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(5) as ex:list(ex.map(proposal,[p for p in sets if len(sys.argv)==1 or str(p[0]) in sys.argv[1:]]))
