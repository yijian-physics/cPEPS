"""Orchestration of the archived full zero-momentum spectroscopy at variable grade."""
from params import *
import calculate as a, levels21 as lv, count21
from threadpoolctl import threadpool_limits
import resource,gc
def init():
 global m,ts,rot,perms
 model();m=a.m;os.chdir(root)
 lv.model=lambda n:(m.ix,m.w[:n],np.sqrt(.5/m.a[:n]))
 count21.sectors=[(0,0)]
 D=count21.modes(17)[0,0]
 ts={};rot={};perms={}
 for k in range(12,18):
  tt=tuple(t for t in D if len(t)%2==k%2 and lv.grade(t)<=k)
  assert max(max((i*i+j*j for i,j in t),default=0) for t in tt)<=81
  assert all(sum(x for x,y in t)==sum(y for x,y in t)==0 for t in tt)
  ids={lv.key(t):i for i,t in enumerate(tt)}
  sy=[np.array([ids[lv.key(u)] for u in lv.transforms(tt,g)]) for g in lv.group]
  # The unique rotation representative at momentum zero is the first group element.
  ts[k]=tt;perms[k]=sy;rot[k]=lv.transforms(tt,lv.group[0])
  log('active grade',k,'parity',k%2,'basis',len(tt))
def data(stage,indices):
 keys=['x','h','w','e']+(['V'] if stage=='prod' else [])
 arr=[]
 for i in indices:
  with np.load(root/'fields'/f'{stage}_{i:04}.npz') as f:
   arr.append([f[key] for key in keys])
 return [np.concatenate(v) for v in zip(*arr)]
def train(k):
 t=time.time()
 p=root/'maps'/f'K{k}.npz'
 if p.exists():return
 n=len(ts[k]);sym=perms[k]
 log('train',k,'n',n)
 M=0.
 # Keep the original 512-field sum order, and use archived Fourier and Gram routines.
 for j in range(0,96,4):
  x,h,w,e=data('tr',range(j,j+4))
  P,D=lv.values(x,h,ts[k])
  M+=lv.matrices(P,D,w,e)
  del P,D
  if k>=16 and (j==0 or (j+4)%16==0):log('grams',k,j+4,96,time.time()-t)
 A=np.empty_like(M)
 # Same eight-element symmetry average as spectrum67.ttrain, tiled to limit workspace.
 for start in range(0,n,128):
  rows=slice(start,start+128)
  A[:,rows]=sum(M[:,u[rows]][:,:,u] for u in sym)/len(sym)
 del M;gc.collect()
 log('eigensolve',k,time.time()-t)
 if k>=16:
  np.save(root/'logs'/f'gram{k}.npy',A)
 T,E,l=lv.fit(*A)
 assert np.isfinite(T).all() and T.shape==(n,8)
 log('fit done',k,'min/max',l,'eigenvalues',E,'sec',time.time()-t,'peak kB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 assert l>1e-9,(k,l)
 save(p,T=T,E=E,min_rel=l,cost=np.array([lv.grade(t) for t in ts[k]]),time_s=time.time()-t)
 if k>=16:(root/'logs'/f'gram{k}.npy').unlink()
def project(arg):
 # Same zero-momentum orbit average as spectrum67.measure. V uses consistent weights.
 k,i=arg
 p=root/'samples'/f'K{k}_{i:04}.npz'
 if p.exists():return
 x,h,w,e,V=data('prod',[i])
 P,D=lv.values(x,h,rot[k])
 U,Du=np.split(B[k].T@np.hstack((P,D)),2,axis=1)
 U,Du=np.ascontiguousarray(U),np.ascontiguousarray(Du)
 Y=U.view(float)
 G=np.concatenate((lv.matrices(U,Du,w,e),((Y*(w*V).repeat(2))@Y.T)[None]))
 assert np.isfinite(G).all()
 save(p,G=G)
def measure(ks):
 global B
 B={k:np.load(root/'maps'/f'K{k}.npz')['T'] for k in ks}
 jobs=[(k,i) for i in range(512) for k in ks]
 t=time.time()
 with mp.get_context('fork').Pool(JOBS) as pool:
  for j,_ in enumerate(pool.imap_unordered(project,jobs,chunksize=2),1):
   if j%256==0 or j==1:log('projected',ks,j,len(jobs),'elapsed',time.time()-t)
def large(k):
 with threadpool_limits(limits=int(os.environ.get("FIT_BLAS","8")),user_api='blas'):train(k)
if __name__=='__main__':
 init();start=time.time()
 ks=list(map(int,sys.argv[2:]))
 if sys.argv[1]=='small':
  with mp.get_context('fork').Pool(min(JOBS,len(ks))) as pool:pool.map(train,ks)
 elif sys.argv[1]=='large':
  for k in ks:large(k)
 elif sys.argv[1]=='project':measure(ks)
 log('finished',sys.argv[1:],time.time()-start)
