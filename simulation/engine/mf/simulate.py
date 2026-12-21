import hmass as hm
from hmass import clock,np,sys,Path,a
def record(x,e,z,w):
 m=hm.m;t=a.sz
 V=.5*((x*x)@(m.F**2)-m.area*a.C)
 h=m.w[:t]*x[:,:t]+z[:,:t]*m.sa[:t]
 return x[:,:t].copy(),h,e+hm.dm*V,V,w
def check(x,d,rng):
 u,e,z=hm.evalx(x)
 r=rng.normal(size=x.shape);r*=hm.sd
 f=lambda t:2*hm.evalx(x+t*r)[0]
 diff=(f(.00001)-f(-.00001))/.00002
 err=np.max(abs(diff-2*(z*r/hm.m.sa).sum(1)))
 p=rng.normal(size=x.shape)
 xn,un,en,zn,pn=hm.step(x,u,e,z,p,3,.51,d)
 xr,_,_,_,pr=hm.step(xn,un,en,zn,-pn,3,.51,d)
 rev=max(np.abs((xr-x)/hm.sd).max(),np.abs(p+pr).max())
 print('gradient, reverse',err,rev)
 assert err<.0001 and rev<1e-8
 return err,rev
def run(tag,j):
 name='runs/'+tag+'_'+str(j)+'.npz'
 if Path(name).exists():return
 t=clock();hm.init(tag);m=hm.m;setup=clock()-t
 print('setup',tag,j,setup)
 B=16;K=64;W=12
 rng=np.random.default_rng([214707,ord(tag[0]),int(tag[1:]),j])
 d=1+.4*np.exp(-16*(m.A-1)*3)
 t=clock();x=hm.draw(128,3000+j)[0][:B].copy()
 u,e,z=hm.evalx(x);starts=clock()-t
 tests=check(x[:8],d,np.random.default_rng(735)) if j==0 else ()
 hmc=[];acc=[];dh=[];mon=[]
 t=clock()
 for i in range(-W,K):
  if i==0:warm=clock()-t;t=clock()
  p=rng.normal(size=x.shape)
  xn,un,en,zn,pn=hm.step(x,u,e,z,p,3,rng.uniform(1.35,1.65,(B,1))/3,d)
  de=hm.H(xn,un,pn)-hm.H(x,u,p)
  assert np.isfinite(de).all()
  yes=np.log(rng.random(B))<-de
  for v,y in zip([x,u,e,z],[xn,un,en,zn]):v[yes]=y[yes]
  acc.append(yes);dh.append(de);mon.append(x[:,0].copy())
  if i>=0:hmc.append(record(x,e.copy(),z,np.ones(B)))
  if (i+1)%16==0:print('step',i+1,'cpu',clock()-t,'acc',np.mean(acc))
 keep=clock()-t
 his=[];t=clock()
 for b in range(B*K//128):
  xx,ll=hm.draw(128,1000+j*8+b)
  uu,ee,zz=hm.evalx(xx)
  his.append(record(xx,ee,zz,np.exp(ll-2*uu)))
 imp=clock()-t
 data={prefix+k:np.concatenate(v) for prefix,L in [('h',hmc),('i',his)] for k,v in zip('xheVw',zip(*L))}
 print('times',setup,starts,warm,keep,imp)
 np.savez(name,**data,acc=acc,dh=dh,mon=mon,tests=tests,times=[setup,starts,warm,keep,imp])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
