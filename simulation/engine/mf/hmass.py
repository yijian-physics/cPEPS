import sys,os,time,math,numpy as np
import evaluate67 as ev,calculate as a
from highshift import shift
from pathlib import Path
clock=time.process_time
def init(tag):
 global m,sd,fac,dm
 ev.setup(tag);m=ev.m
 sd=np.sqrt(.5/m.a);fac=np.sqrt(2/m.w)
 dm=shift(a.geo,a.R,m.L)
def evalx(x):
 u,e,z=ev.physical(x)
 return u,e,z
def draw(n,beg):
 x,ll=map(np.concatenate,zip(*(a.draw(52000+j) for j in range(beg,beg+n//128))))
 return x,ll
def step(x,u,e,z,p,steps,dt,d):
 # y=x/(sd*d), reference Hamiltonian .5 (y^2+p^2)
 y=x/(sd*d);p=p.copy();c=np.cos(dt);s=np.sin(dt)
 for i in range(steps):
  p-=.5*dt*((d*d-1)*y+fac*d*z)
  y,p=c*y+s*p,c*p-s*y
  x=y*(sd*d)
  u,e,z=evalx(x)
  p-=.5*dt*((d*d-1)*y+fac*d*z)
 return x,u,e,z,p
def H(x,u,p):return .5*((x/sd)**2+p*p).sum(1)+2*u
def pilot(tag):
 t=clock();init(tag);print('setup',clock()-t)
 t=clock();x,ll=draw(128,10000);print('gen',clock()-t)
 t=clock();u,e,z=evalx(x);print('eval128',clock()-t)
 w=np.exp(ll-2*u);w=w/w.sum()
 print('ESS',1/(w@w),'ranges',np.sqrt(w@(x/sd)**2)[:12])
 rng=np.random.default_rng(951)
 ix=rng.choice(128,16,p=w);x,u,e,z=[q[ix] for q in (x,u,e,z)]
 d=1+0.4*np.exp(-16*(m.A-1)*3)
 p=rng.normal(size=x.shape);t=clock();v=H(x,u,p)
 for k in [2,3,4,5]:
  xn,un,en,zn,pn=step(x,u,e,z,p,k,1.68/k,d)
  err=H(xn,un,pn)-v
  print(k,'acc',np.exp(np.minimum(0,-err)).mean(),'deltaH',np.percentile(err,[0,50,100]),'time',clock()-t);t=clock()
if __name__=='__main__':pilot(sys.argv[1])
