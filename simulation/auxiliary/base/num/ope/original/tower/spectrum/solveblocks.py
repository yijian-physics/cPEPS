"""Solve simultaneous spin/parity eigenproblems, including paired block jackknives."""
from pathlib import Path
import sys,os,json,math
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[var]='1'
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
path=Path(__file__).resolve().parent
def read(f):return json.loads(Path(f).read_text())
def load(tag):
 meta=read(path/(tag+'.json'))
 with np.load(path/(tag+'.npz')) as z:v=z['mat']
 return meta,v
def matrices(meta,y,J,par,cut,p,a=2):
 indices=[j for j,k in enumerate(meta['channels'][str(J)]) if len(k)<2 or (len(k)==2 and max(k)<=cut%10) or (len(k)==3 and cut>=10)]
 pos={v:u for u,v in enumerate(indices)}
 width=p*len(pos)
 F=np.zeros((len(y),3,width,width))
 for j,(l,h,k) in enumerate(meta['pairs']):
  if J!=l or h not in pos or k not in pos:continue
  r=pos[h]*p;s=pos[k]*p
  w=y[:,par,([0,a,a+2] if y.shape[2]==5 else [0,1,2]),j,:p,:p]
  F[:,:,r:r+p,s:s+p]=w;F[:,:,s:s+p,r:r+p]=w.transpose(0,1,3,2)
 return (F+F.swapaxes(2,3))*.5
def replicas(y,block):
 r=y.reshape(-1,block,*y.shape[1:]).mean(1)
 return np.concatenate([r.mean(0,keepdims=True),(r.sum(0)-r)/(len(r)-1)])
def solve(B,dm=0.,n=4,vec=False):
 if not vec:return np.array([eigh(H+V*d,N,subset_by_index=(0,min(n,len(N))-1),eigvals_only=True,check_finite=False) for (N,H,V),d in zip(B,np.broadcast_to(dm,(len(B),)))])
 return [eigh(H+V*d,N,subset_by_index=(0,min(n,len(N))-1),check_finite=False) for (N,H,V),d in zip(B,np.broadcast_to(dm,(len(B),)))]
def blocks(meta,mat,cut=3,p=7,a=2,block=2):
 return {(J,s):replicas(matrices(meta,mat,J,s,cut,p,a),block) for J in range(5) for s in [0,1]}
def values(B,dm,**kw):
 E={k:solve(v,dm,**kw) for k,v in B.items()}
 vacuum=E[0,0][:,0];out={'vac':vacuum}
 for (J,s),y in E.items():
  for j in range(y.shape[1]):
   if not (J or s or j):continue
   out[str(J)+('o' if s else 'e')+str(j-int(not(J or s)))]=y[:,j]-vacuum
 return out
def jk(z):
 n=len(z)-1
 return np.array([z[0],z[1:].std(axis=0)*np.sqrt(n-1),(n-1)*(z[1:].mean(axis=0)-z[0])])
def stress(v):return {k:3*y/v['2e0'] for k,y in v.items() if k!='vac'}
def fmt(v):return '%7.4f(%03d)'%(v[0],round(v[1]*1e4))
if __name__=='__main__':
 for tag in sys.argv[1:]:
  m,Y=load(tag);R=m['R']
  for cut in [0,2,3]:
   B=blocks(m,Y,cut)
   cond=max(np.linalg.cond(f[0,0]) for f in B.values())
   E=values(B,0)
   d=stress(E)
   print(tag,cut,round(cond),fmt(jk(E['vac'])),fmt(jk(E['2e0']*R)),*[fmt(jk(d[k])) for k in ['0o0','0e0','1o0','1e0','2o0','0o1','3o0','2e1','0e1']],flush=True)
