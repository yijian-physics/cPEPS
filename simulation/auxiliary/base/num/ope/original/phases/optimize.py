from engine import *
def support(c,t,v,o=160):
 P,lw,M,co,si,z=c.quad(o,len(v))
 k,_=c.params(t)
 w=np.exp(lw-(c.arr['S']@k)@P[:5]-z[:,None])@(M[0]@np.outer(v,v).ravel())
 u=w.reshape(-1,4)
 return np.r_[w.mean()**2/(w**2).mean(),(u.mean(0)**2/(u**2).mean(0)).min(),w.max()/w.sum()]
def prof(c,B,t,o=160,p=Pmax):
 M=chunks(c,B,t,p=p,o=o).mean(0)
 dm,y,v=root(M,c.R)
 return M,dm,y,v
def regular(c):
 return (c.R/4)**2*np.array([.42,.115,.16,.18,.32,.022,.022,.03])
def summary(c,t,B,dm,mode='all'):
 e,g,v,d=fast(c,B,t,dm,144)
 return dict(t=t,E=e,grad=g,ess=support(c,t,v),coeff=v/v[0],dm=dm)
def minimize_at(c,B,x,dm,center,reg,limit=35,o=144,p=Pmax,ip=None,rtol=1e-9):
 if ip is None:ip=np.arange(8)
 # Scale to solve the preconditioned energy model with L-BFGS.
 def func(a):
  t=x.copy();t[ip]=a/s[ip]
  try:
   e,g,v,_=fast(c,B,t,dm,o,p)
   if not np.isfinite(e) or (c.R>=4 and support(c,t,v,96)[0]<.625) or e<min(-1.5*c.R**2,eref-1.0) or e<eref-1.5:
    raise ValueError('bad')
   d=t-center
   return e+.5*(reg*d)@d,((g+reg*d)/s)[ip]
  except (ValueError,np.linalg.LinAlgError,FloatingPointError):
   return eref+1.,np.zeros(len(ip))
 s=np.array([1.,.3,.8,.9,1.3,.18,.35,.27])
 eref=fast(c,B,x,dm,o,p,grad=False)[0]
 lim=np.array([.32,.8,.56,.5,.38,1.1,.9,.85])
 bounds=list(zip(((center-lim)*s)[ip],((center+lim)*s)[ip]))
 rr=minimize(func,(x*s)[ip],method='L-BFGS-B',jac=True,bounds=bounds,options=dict(maxiter=limit,maxcor=15,ftol=rtol,gtol=1.e-6,maxls=15))
 t=x.copy();t[ip]=rr.x/s[ip]
 return t,dict(success=rr.success,n=rr.nfev,res=np.max(abs(rr.jac)),cost=rr.fun)
def main(c,mul=1):
 if c.R==6:mul=5.0
 tic=time.process_time();t=initial(c);B=train(c,t)
 center=t.copy();reg=regular(c)*mul
 if c.R==6:reg[5:]*=5
 hist=[]
 for i in range(5):
  M,dm,y,v=prof(c,t=t,B=B)
  h=summary(c,t,B,dm)
  h['obs']=y
  print('R',c.R,c.L,i,'m',round(dm+c.m0,5),'t',t.round(3),'UQ',y[2:4].round(4),'support',h['ess'].round(4),'grad',np.round(h['grad'],4),flush=True)
  hist.append(h)
  if i==4:break
  tt,rr=minimize_at(c,B,t,dm,center,reg,ip=np.arange(5) if i==0 else None,o=144)
  est=summary(c,tt,B,dm)
  print(' => delta',est['E']-h['E'],rr,flush=True)
  h['next']=rr
  if i>=2 and np.max(abs(tt-t))<4e-4:break
  t=tt
 return dict(R=c.R,L=c.L,history=hist,seconds=time.process_time()-tic,reg=reg)
def do(pair):
 R,L=pair
 res=main(get(R,L))
 write(here/f'results/eight{R}_{L}.json',res)
if __name__=='__main__':
 if len(sys.argv)==3:do(tuple(map(int,sys.argv[1:])))
 else:
  with ProcessPoolExecutor(5) as pool:list(pool.map(do,sets))
