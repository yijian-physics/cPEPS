"""Fixed-H energy relaxation in the well-conditioned directions of the measured Hessian."""
from draw import *
from jet import *
fitdir=base/'fit'
def key(r,l):return f'{int(10*r)}_{l}'
def groups(tag):
 r,ls=configs[tag]
 if tag=='20':ls=[12,*ls]
 return [(r,l) for l in ls]
def dev(r,l):
 old=r in (2,3,4) and (here/f'refined/p{int(r)}_{l}.json').exists()
 if old:return restore(r,l,'d')
 return restore(r,l,'a')
def anchor(r,l):
 a,b=(2,3) if r<=3 else (3,4)
 def t(j):
  cutoff=min(8,l/r) if j!=3 else 6
  return np.array(load(here/f'refined/p{j}_{int(j*cutoff)}.json')['center'])
 # Retain the L/R=8 increment at R=3 even though it was missing from the previous work.
 def u(j):
  if j==3 and l/r>=8:
   return t(3)+.5*sum(t(i)-np.array(load(here/f'refined/p{i}_{6*i}.json')['center']) for i in (2,4))
  return t(j)
 return (1-min(1,max(0,r-a)))*u(a)+min(1,max(0,r-a))*u(b)
def makeH(c,B,t,o=144):
 a=[jets(c,B,t,slice(j,j+512),o) for j in range(0,c.n,512)]
 M,G,K=[np.mean(y,0) for y in zip(*a)]
 ret=response(M,G,K,0,c.R,regular(c))
 H=ret['H'];reg=regular(c)
 w,V=np.linalg.eigh(H/np.sqrt(np.outer(reg,reg)))
 S=V/np.sqrt(reg[:,None]*np.maximum(w,0.02))
 return w,S,ret
def step(c,B,t,D,dm,order=144):
 e0=fast(c,B,t,dm,order,grad=False)[0]
 def f(z):
  try:
   if np.max(abs(D@z))>.60:raise ValueError()
   e,g,v,_=fast(c,B,t+D@z,dm,order)
   if e<e0-.4 or not np.isfinite(e):raise ValueError()
   return e,D.T@g
  except (np.linalg.LinAlgError,ValueError):return e0+2,np.zeros_like(z)
 ans=minimize(f,np.zeros(D.shape[1]),jac=True,method='BFGS',options=dict(gtol=2.e-6,maxiter=18))
 u=t+D@ans.x
 e,g,v,_=fast(c,B,u,dm,order)
 ess=support(c,u,v)
 return u,dict(ess=ess,g=g,loss=e-e0,grad=np.max(abs(D.T@g)),step=max(abs(u-t)),n=ans.nfev)
def record(c,B,t,dm=0,o=192):
 M=chunks(c,B,t,o=o).mean(0)
 y,v=meas(M,c.R,dm)
 return dict(t=t,theta=c.params(t)[1],dm=dm,y=y,src=v,ess=support(c,t,v))
def matched(c,B,t,D,dm=0):
 history=[]
 for i in range(10):
  z,f=step(c,B,t,D,dm)
  M,d,y,v=prof(c,B,z,o=192)
  history.append(dict(inmass=dm,outmass=d,opt=f))
  t=z
  if abs(d-dm)<2e-5:break
  dm=d
 return t,d,history
def build(pair):
 r,l=pair;k=key(r,l);c=dev(r,l);t=anchor(r,l);B=train(c,t)
 np.save(fitdir/f'b{k}.npy',B)
 w,S,h=makeH(c,B,t)
 rec={'warm':record(c,B,t),'base':record(c,B,np.zeros(8))}
 for n in (3,4,5):
  D=S[:,-n:]
  u,f=step(c,B,t,D,0)
  rec['m'+str(n)]=dict(**record(c,B,u),opt=f)
 D=S[:,-4:]
 h=.012*(3/r)**1.6
 for s in (-1,1):
  u,f=step(c,B,rec['m4']['t'],D,h*s)
  rec['d'+str(s)]=dict(**record(c,B,u,h*s),opt=f)
 z,d,hist=matched(c,B,rec['m4']['t'],D)
 rec['matched']=record(c,B,z,d)
 for s in (-1,1):
  u,f=step(c,B,z,D,d+h*s)
  rec['p'+str(s)]=dict(**record(c,B,u,d+h*s),opt=f)
 out=dict(R=r,L=l,m0=c.m0,n=c.n,ref=t,metric=S,eig=w,states=rec,history=hist,h=h,mass=c.m0+d)
 write(fitdir/f'f{k}.json',out)
 print(k,'mass',round(c.m0+d,5),'warm',rec['warm']['y'][:4].round(4),'refit',rec['m4']['y'][:4].round(4),'grad',np.round([j['opt']['grad'] for j in rec.values() if 'opt' in j],6),'ess',round(min(j['ess'][0] for j in rec.values()),3),'eig',w[:5].round(4),len(hist),flush=True)
if __name__=='__main__':
 pairs=sum([groups(tag) for tag in sys.argv[1:]],[])
 with ProcessPoolExecutor(3) as ex:list(ex.map(build,pairs))
