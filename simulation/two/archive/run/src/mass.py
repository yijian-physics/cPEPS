import numpy as np,os,sys,time,json,hashlib,functools
from pathlib import Path
from multiprocessing import Pool
home=Path(__file__).resolve().parents[2];work=home/'work';res=home/'run/out'
i=int(sys.argv[2]);geometry=sys.argv[1];sq=geometry=='T'
lib=work/('square' if sq else 'spectroscopy' if i<=300 else 'scaling')
sys.path.insert(0,str(lib))
if sq:
 from excitations import Wave,Space
else:
 from sampling import Fast
 from deep import Deep
@functools.lru_cache(None)
def base():
 v=Wave.load(i) if sq else Fast(i)
 return v
def draw(j,v,B=128):
 m=v.m;rng=np.random.default_rng(632260300+(1100000 if sq else 0)+i*1000+j)
 if sq:
  x,ll=v.flow.draw(rng,B,24,5.,.14)
  u,e,h,guard=v.evaluate(x)
  V=.5*((x*x)@(m.F**2)-m.area*m.C)
  e+=m.V(x)
 else:
  x,ll=v.guide.draw(rng,B,22,5.)
  if j%4:
   g=np.array([1.23,1.12,1.12,1.12]+[1.045]*5)
   ll+=np.log(g).sum()-(x[:,:9]**2)@((g*g-1)*m.a[:9]);x[:,:9]*=g
  u,e,z=v.eval(x);h=x*m.w+z*np.sqrt(m.A)
  V=.5*((x*x)@(m.b.F**2)-m.area*m.b.wick)
  e+=m.b.energy(x)
 e+=.5*m.r*m.area*v.delta+29*v.delta*V+7.25*m.area*v.delta**2
 return dict(x=x,h=h,e=e,V=V+.5*m.area*v.delta,w=np.exp(ll-2*u),u=u)
def inp():
 return lib/(f'out/square{i}_cpeps.npz' if sq else f'inputs/sphere{i}_cpeps.npz')
def name(k='fit'):return res/f'{geometry}{i}_{k}.npz'
def sel(v):
 # In the existing dictionary select filtered powers with decay time >=1/16,
 # plus the four guard filters, retaining all quadratic shells.
 return [k for k,s in enumerate(v.s) if (k<4 or (s['t']>=.0625 and s['L']<=12*v.m.R and s.get('d',s.get('deg',4))<=10)) and k<263]
@functools.lru_cache(None)
def plans():
 v=base();return [v.m.plan(v.s[j]) for j in sel(v)] if sq else [v.s[j] for j in sel(v)]
def response(j):
 v=base();m=v.m
 if not sq and i==300 and j<64:
  with np.load(work/'ctns_R3_local/cache'/f'r{18000+j}.npz') as a:
   x=a['x'];w=a['w'];V=a['V2'];z=a['z']
 else:
  a=draw(j,v);x=a['x'];w=a['w'];V=a['V'];z=(a['h']-x*m.w)/np.sqrt(m.A)
 if sq:
  y,J,gs=m.features(x,plans());ind=m.ind
 else:
  y,J,g=m.feats(x,plans(),'d');ind=np.arange(m.L+1)**2;gs=[(slice(g1.shape[1]),g1) for g1 in g]
 J[:,:len(ind)]-=2*np.add.reduceat(x*z*np.sqrt(m.A),ind,axis=1)
 for l,(idx,t) in enumerate(gs,len(ind)):J[:,l]-=np.sum(t*z[:,idx],axis=1)
 C=np.column_stack([np.ones(len(x)),V,J])
 return (C.T*w)@C, w@w
def solve(Q,l2):
 C=Q[1:,1:]/Q[0,0]-np.outer(Q[0,1:],Q[0,1:])/Q[0,0]**2
 H=C[1:,1:];s=np.sqrt(np.maximum(np.diag(H),1.e-16))
 c=np.linalg.solve(H/s[:,None]/s+np.eye(len(s))*l2,-C[0,1:]/s)/s
 return c
def val(Q,c):
 C=Q[1:,1:]/Q[0,0]-np.outer(Q[0,1:],Q[0,1:])/Q[0,0]**2
 v=np.r_[1,c];return np.sqrt(max(0,v@C@v))
def adapt(d,ix,c,dm):
 k='b' if sq else 'local_nonlinear_coeff';b=d[k].copy()
 p=len(b)-len(json.loads(str(d['specs'])));b[:p]+=dm*c[:p];b[p+np.asarray(ix)]+=dm*c[p:]
 return b
def train(n,p):
 t=time.time();v=base();ix=sel(v)
 with Pool(p) as pool:q,s=zip(*pool.map(response,range(n),chunksize=1))
 Q=sum(q);A=sum(q[::2]);B=sum(q[1::2])
 print(i,len(ix),Q[0,0]**2/sum(s),'time',time.time()-t)
 for l in [1.e-8,1.e-6,1.e-4]:
  c=solve(A,l);print(l,val(A,c),val(B,c),max(abs(c)))
 c=solve(Q,1.e-7);d=dict(np.load(inp()));mass=float(d['mass']);mt=.2188 if sq else (.235 if i==300 else .2188+.147/(i/100)**2)
 b=adapt(d,ix,c,mt-mass)
 np.savez_compressed(name(),idx=ix,cm=c,half=solve(A,1.e-7),strong=solve(Q,1e-5),old=mass,target=mt,b=b,n=n,sha=v.digest,validation=val(B,solve(A,1e-7)),Q=Q,ESS=Q[0,0]**2/sum(s))
 if not sq and i==300:
  cert=work/'cert';state=cert/'out/state300_L72.npz';a=dict(np.load(work/'growth/out/state300_L72.npz'))
  a['b']=b;np.savez(state,**a)
  import subprocess
  subprocess.run([sys.executable,'-c','import cpeps;cpeps.export(300)'],cwd=cert,check=True)
  assert np.allclose(np.load(cert/'out/sphere300_cpeps.npz')['local_nonlinear_coeff'],b)
if __name__=='__main__':train(*map(int,sys.argv[3:]))
