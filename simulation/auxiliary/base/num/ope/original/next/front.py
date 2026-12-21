from pathlib import Path
import sys,os,json,time
here0=Path(__file__).resolve().parent
sys.path.insert(0,str(here0.parent/'paper'))
os.environ.setdefault('PAPER_CACHE',str(here0/'cache'))
from env import *
import hashlib
arr=here0/'run'
i=250;L=30
def key(g,j):return f'{g}250_{j}'
def read(g,j):
 path=raw/(key(g,j)+'.npy')
 return np.load(path,mmap_mode='r').reshape(-1,2,2,961)
def get(g):
 if g=='t':
  import flat
  return flat.make(i,L)
 st=anchor(i)
 return st,core.kernel(st)
def draw(g,j):
 st,K=get(g)
 m=K.m;t=m.frozen_theta.copy()
 sg.SeparableField=lambda m:K.sf
 a=sg.BinaryAction(m,t)
 x=np.random.default_rng(94).normal(size=(2,2,2,m.n))
 v,d=a(x,t);v0,d0=m.action_and_grad_z(x,t)
 np.testing.assert_allclose(v,v0,atol=2e-10);np.testing.assert_allclose(d,d0,atol=2e-10)
 m.action_and_grad_z=a
 seed=87012500+int(g=='t')*100+j
 n=3072 if j==0 else 4096
 sim=sg.PersistentHMC(m,t,chains=4,seed=seed)
 print('start',g,j,n,flush=True)
 rec=sim.sample(draws=n,burn=384,adapt=192)
 samples,info=rec['z'],rec['diagnostics']
 dst=raw/(key(g,j)+'.npy');np.save(dst,samples)
 with dst.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 write(arr/(key(g,j)+'.json'),dict(proposal_r=m.p.r,draws=n,seed=seed,info=info,sha256=sha))
 print('done',g,j,n,info['acceptance_by_chain'],sha,flush=True)
if __name__=='__main__':draw(sys.argv[1],int(sys.argv[2]))
