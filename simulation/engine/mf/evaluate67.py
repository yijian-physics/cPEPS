"""Re-evaluate the chosen fit on new independent fields and independent paths."""
import calculate as a
import os,sys,time,numpy as np,multiprocessing as mp
from pathlib import Path
from series import ev
here=Path(__file__).parent.resolve()
sys.path.insert(0,str(here/'sphere/archive/work/cert'))
import tail, residual as rr, quality as tq
def setup(id):
 global m,par,b,star,geo,of,score
 data=np.load('output/'+id+'/new.npz')
 a.setup(id,int(data['L']));par=data['parent'];b=data['b']
 m=a.m;of=a.of;geo=a.geo
 a.correction(par);star=-1.806 if geo=='s' else -.825
 if id in ('s300','t200'):
  score=rr.Score(m) if geo=='s' else tq.Driving(m)
def physical(x):
 F,J,Z=a.feats(x,True)
 U0=F[:,4]*58/48
 diff=b.copy();diff[4]-=58/48
 val,p,q=a.link(F@diff,48)
 v=p[:,None]*diff;v[:,4]+=58/48
 z=np.einsum('bij,bj->bi',Z,v)
 gd=Z@diff
 e=(J*v).sum(1)+.5*(q*(gd*gd).sum(1)-(z*z).sum(1))
 V=m.b.energy(x) if geo=='s' else m.V(x)
 return U0+val,V+e,z
def moments(x,w,r,z,rng):
 if geo=='s':
  c,d,W=tail.hi(m.R,m.L)
  F=m.b.F;H=z*m.sa
  M=tail.moments(m,x*F,H*F)
  v,v4,_=tail.wickbounds(m,M,m.b.wick,1.)
  t=rng.exponential(size=len(x))/W
  f=F*np.exp(-t[:,None]*m.w);ct=(f*f)@(.5/m.a)/m.area
  Mt=tail.moments(m,x*f,H*f)
  vv,vv4,dv=tail.wickbounds(m,Mt,ct,np.exp(-W*t))
  B=vv/W**2;BW=v4*vv4/W**2;H2=dv/W**2
 else:v,B,BW,H2=tq.tail(m,x,z*m.sa,rng)
 Y=np.array([np.ones(len(w)),r,r*r,v,B,B*r*r,BW,H2])
 return (Y@w)/len(w)
def test(j):
 path=of/f'v{j}.npz'
 if path.exists():return j
 x,ll=a.draw(2000+j);u,e,z=physical(x)
 w=np.exp(ll-2*u)
 assert np.isfinite(w).all() and np.isfinite(e).all()
 V=.5*((x*x)@(m.F**2)-m.area*a.C)
 t=a.sz;h=m.w[:t]*x[:,:t]+z[:,:t]*m.sa[:t]
 more={}
 if a.tag in ('s300','t200'):
  more=dict(mom=moments(x,w,e-star,z,np.random.default_rng(661883920+j+a.baseid*1000)))
 np.savez(path,x=x[:,:t],w=w,e=e,h=h,V=V,**more)
 return j
def center(j):
 dst=of/f'p{j}.npy'
 if dst.exists():return j
 rng=np.random.default_rng(1012880620+j+a.baseid*1000)
 if geo=='s':
  T,N,K=1.36,64,64
  X,lg=m.flow.draw(rng,1,22,5.)
  z,y,lr=rr.guided(m,score,np.repeat(X,K,axis=0),T/2,N,rng)
  pieces=[rr.transfer(m,z[:,:,k:k+8],T/(2*N)) for k in range(0,K,8)]
  del z
  v,c=[np.concatenate([p[jj] for p in pieces],axis=-1) for jj in (0,1)];lo=pieces[0][2]
  u,e,zz=physical(y);w=np.exp(-u);r=e-star
  q=rr.pairmeans(m,v,c,lo,T,star,r*w*lr,K)
  norm=w*w*lr
  out=np.r_[np.mean(norm),np.mean(norm*r),np.mean(norm*r*r),q[:,0]]*np.exp(lg)
 else:
  T,N,K=.8,40,64
  x,ll=a.flat.mt.b.source(1158856000+j,1)
  y,lr,V,C,lo=tq.arm(m,score,np.repeat(x,K,axis=0),rng,T*.5,N)
  u,e,zz=physical(y);r=e-star
  p=np.exp(.5*ll+lr-u)*r
  q=tq.combine(m,K,V,C,lo,T,p,star)
  # independent arms give an unbiased normalization using the endpoint of each free half path
  norm=np.exp(ll+lr-2*u)
  out=np.r_[np.mean(norm),np.mean(norm*r),np.mean(norm*r*r),q[:,0]]
 assert np.isfinite(out).all()
 np.save(dst,out)
 return j
def run(fun,lo,hi,workers):
 t=time.time()
 with mp.Pool(workers) as p:
  for k,j in enumerate(p.imap_unordered(fun,range(lo,hi))):
   if k%8==0 or k+1==hi-lo:print(fun.__name__,a.tag,k+1,hi-lo,round(time.time()-t,2),flush=True)
if __name__=='__main__':
 setup(sys.argv[1]);run(dict(v=test,p=center)[sys.argv[2]],*map(int,sys.argv[3:6]))
