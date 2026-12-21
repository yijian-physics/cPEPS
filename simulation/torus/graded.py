"""K=17 Fourier Ritz problem. Training is an exact orthogonal decomposition
of the stabilizer average in spectrum67.ttrain. Use the original lv.fit in
each independent block. No rank cutoff or truncation within a block.
"""
from pathlib import Path
import os,sys, time, gc, resource, multiprocessing as mp
root=Path(__file__).resolve().parent/sys.argv[1]
sys.path.insert(0,str(root))
import params as par
import numpy as np
import scipy.sparse as sp
import calculate as a, levels21 as lv, count21
from torus_ritz import data
from params import log, save
from threadpoolctl import threadpool_limits
def initialize(keys):
 global m,terms,rots
 par.model();m=a.m;os.chdir(root)
 lv.model=lambda n:(m.ix,m.w[:n],np.sqrt(.5/m.a[:n]))
 count21.sectors=list(dict.fromkeys(momentum(k) for k in keys))
 D=count21.modes(17)
 terms={};rots={}
 for key in keys:
  p=momentum(key);r=int(key[-1])
  ts=tuple(t for t in D[p] if len(t)%2==r)
  assert max(max((x*x+y*y for x,y in t),default=0) for t in ts)<=81
  assert all((sum(x for x,y in t),sum(y for x,y in t))==p and lv.grade(t)<=17 for t in ts)
  terms[key]=ts
  rr=[];seen=set()
  for g in lv.group:
   q=lv.op(g,p)
   if q not in seen:
    rr.append(g);seen.update([q,lv.neg(q)])
  rots[key]=rr
 gc.collect()
def momentum(key):return divmod(int(key[:-1]),10)
def blocks(key):
 ts=terms[key];p=momentum(key);identity=sp.eye(len(ts),format='csr')
 lookup={lv.key(t):i for i,t in enumerate(ts)}
 def perm(g):
  assert lv.op(g,p)==p
  return np.array([lookup[lv.key(u)] for u in lv.transforms(ts,g)])
 def split(V,u):
  A=(V.T@V[u]).tocsc();A.eliminate_zeros()
  assert np.all(np.diff(A.indptr)==1) and np.allclose(np.abs(A.data),1.)
  j=A.indices;sg=np.sign(A.data);i=np.arange(len(j))
  assert np.array_equal(j[j],i)
  for sign in (1,-1):
   fix=i[(j==i)&(sg==sign)];pair=i[j>i]
   f=len(fix);b=len(pair)
   ii=np.r_[fix,pair,j[pair]];jj=np.r_[np.arange(f+b),f+np.arange(b)]
   v=np.r_[np.ones(f),np.full(b,1/np.sqrt(2)),sg[pair]*sign/np.sqrt(2)]
   W=sp.csr_matrix((v,(ii,jj)),shape=(len(j),f+b))
   yield sign,(V@W).tocsr()
 if p==(0,0):
  sx,sy,sw=map(perm,[(0,-1,1),(0,1,-1),(1,1,1)])
  for ix,V in split(identity,sx):
   for iy,U in split(V,sy):
    if ix==iy:
     for _,Z in split(U,sw):yield [Z]
    elif ix==1:yield [U,U[sw]]
 elif p[1]==0 or p[0]==p[1]:
  sym=perm((0,1,-1) if p[1]==0 else (1,1,1))
  for _,V in split(identity,sym):yield [V]
 else:yield [identity]
def train(key):
 out=root/'maps'/f'S{key}.npz'
 if out.exists():return
 t=time.time();ts=terms[key];n=len(ts)
 dec=list(blocks(key))
 sz=[(d[0].shape[1],len(d)) for d in dec]
 Q=sp.hstack(sum(dec,[]),format='csr');assert Q.shape==(n,n)
 assert np.max(np.abs((Q.T@Q-sp.eye(n)).data),initial=0)<1e-12
 del Q
 log('train',key,n,sz)
 M=[0. for d in dec]
 for j in range(0,96,4):
  x,h,w,e=data('tr',range(j,j+4))
  P,D=lv.values(x,h,ts)
  for i,dd in enumerate(dec):
   for V in dd:
    if V.shape[1]==n:p,d=P,D
    else:p,d=np.ascontiguousarray(V.T@P),np.ascontiguousarray(V.T@D)
    G=lv.matrices(p,d,w,e)
    if j==0 and V is dd[0]:M[i]=G
    else:M[i]+=G
    del G,p,d
  del P,D
  if j==0 or (j+4)%24==0:log('grams',key,j+4,round(time.time()-t,2))
 candidates=[];mins=[];full=[]
 for i,dd in enumerate(dec):
  G=M[i];M[i]=None
  if len(dd)>1:G/=len(dd)
  if key=='210':
   from fit_large import fit
   T,E,l=fit(*G,progress=log)
  else:T,E,l=lv.fit(*G)
  mins.append(l);del G
  for V in dd:
   full.append(V@T);candidates.extend(E)
  log('solved',key,i,round(time.time()-t,2),'min_rel',l,'first',E[:3])
 order=np.argsort(np.real(candidates),kind='stable')[:8]
 B=np.column_stack(full)[:,order]
 vals=np.array(candidates)[order]
 assert np.isfinite(B).all() and B.shape==(n,8) and min(mins)>1e-10
 save(out,T=B,E=vals,min_rel=mins,block_dims=sz,time_s=time.time()-t)
 log('saved',key,vals,'elapsed',time.time()-t,'peak kB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def measure(job):
 key,block=job
 out=root/'samples'/f'S{key}_{block:03}.npz'
 if out.exists():return
 j=8*(block%64)+block//64
 x,h,w,e,V=data('prod',range(j,j+8,2))
 M=0.
 for ts in rotated[key]:
  P,D=lv.values(x,h,ts)
  U=np.ascontiguousarray(B[key].T@P);Du=np.ascontiguousarray(B[key].T@D)
  del P,D
  Y=U.view(float)
  M+=np.concatenate((lv.matrices(U,Du,w,e),((Y*(w*V).repeat(2))@Y.T)[None]))
 G=M/len(rotated[key])
 assert np.isfinite(G).all()
 save(out,G=G,sample=np.array([w.sum(),w@w,w@e,w.max()]))
def project(keys):
 global B,rotated
 B={k:np.load(root/'maps'/f'S{k}.npz')['T'] for k in keys}
 rotated={k:[lv.transforms(terms[k],g) for g in rots[k]] for k in keys}
 for ts in sum(rotated.values(),[]):
  for u in ts:lv.factors(u)
 jobs=[(k,b) for k in keys for b in range(128) if not (root/'samples'/f'S{k}_{b:03}.npz').exists()]
 t=time.time();log('projection',keys,len(jobs),'workers',par.JOBS)
 with mp.get_context('fork').Pool(par.JOBS) as pool:
  for i,_ in enumerate(pool.imap_unordered(measure,jobs),1):
   if i==1 or i%64==0:log('projected',i,len(jobs),time.time()-t)
if __name__=='__main__':
 keys=sys.argv[3:];initialize(keys)
 if sys.argv[2]=='train':
  with threadpool_limits(limits=int(os.environ.get('FIT_BLAS','1')),user_api='blas'):
   for k in keys:train(k)
 elif sys.argv[2]=='project':project(keys)
 else:raise ValueError(sys.argv[2])
 log('done',sys.argv[1:])
