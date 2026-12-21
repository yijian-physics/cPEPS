from mass import *
from scipy.linalg import eig
from types import SimpleNamespace
wide=i==300 and not sq
ref=float(np.load(name())['target'])
def tuned():
 f=np.load(name());v=base();assert str(f['sha'])==v.digest
 if sq:
  w=Wave(v.m,v.s,f['b'],v.a,v.offset,v.sigma,v.margin);w.delta=v.delta
 else:
  import vacuum
  old=vacuum.Vacuum.__init__
  def change(self,*args):
   old(self,*args);self.b=f['b'];self.plan=vacuum.Plan(self)
  vacuum.Vacuum.__init__=change
  try:w=Fast(i)
  finally:vacuum.Vacuum.__init__=old
 w.dm=float(f['target']-f['old'])
 return w
def gethigh():
 # The previous high-spin construction uses the same transforms with a different table.
 p=work/'ctns_R3_local';src=(p/'transfer.py').read_text().split('def highbasis():')[1].split('def gram(')[0]
 ns={'here':p/'kern/inputs','np':np}
 exec('def highbasis():'+src,ns)
 return ns['highbasis'](),ns['coeffs']()
@functools.lru_cache(None)
def operators_setup():
 v=tuned();m=v.m
 if sq:
  sp=Space(v);z=np.load(lib/f'out/coeff{i}_128.npz')
  c={'00':np.column_stack([np.eye(len(z['p0'][0]))[:,0],z['p0'][0]]),'01':z['p1'][0,:,None]}
  return v,sp,c,None,None
 sp=Deep(i);a=np.load(lib/f'out/states{i}.npz')
 c={k:a[k] for k in sp.info}
 if wide:h,hc=gethigh()
 else:h,hc=None,None
 return v,sp,c,h,hc
def data(j,v):
 a=draw(j,v);a['e']+=v.dm*a['V']
 return a
def act(sp,d,training=False):
 m=sp.m
 if sq:
  for k,F,D in sp.val(d):yield '0'+str(k),F[:,None,:],D[:,None,:]
 else:
  from operators import eref
  x,h=d['x'][:,:sp.N].copy(),d['h'][:,:sp.N].copy()
  for k,F,D in sp.values(x,h,d['e'],which=sp.info):
   yield k,F,D+eref[i]*F
def gram(F,D,w):
 n=F.shape[-1];A=np.concatenate((F,D),axis=-1).reshape(-1,2*n)
 b=A.T@(A*np.repeat(w/F.shape[1],F.shape[1])[:,None])
 return np.stack([b[:n,:n],b[:n,n:],b[n:,n:]])
def fitpart(j):
 v,sp,c,_,_=operators_setup()
 a=data(j+100,v);w=a['w'];z={}
 for k,F,D in act(sp,a):
  if sq:sel=np.flatnonzero(sp.mask[int(k[-1])]==0)
  else:
   b=sp.info[k];sel=np.flatnonzero((b[:,2]<=15)&(b[:,3]<=6)&(b[:,4]<=2))
  z[k]=gram(np.concatenate((F@c[k],F[:,:,sel]),2),np.concatenate((D@c[k],D[:,:,sel]),2),w),sel
 return z
def update(G,sel,C,k,reg=1.e-6):
 S,H,M=G;r=C.shape[1];off=int(k=='00')
 z=1/np.sqrt(np.maximum(np.diag(S),1.e-40));P=z[:,None]*z
 S=S*P;H=H*P;M=M*P
 Q=np.eye(len(S))
 if off:
  Q[0,1:]=-S[0,1:];Q=Q[:,1:]
 d,U=np.linalg.eigh(Q.T@S@Q);keep=d>1.e-8*d.max()
 W=(Q@U[:,keep])/np.sqrt(d[keep])
 A=W.T@(H+reg*np.diag(np.maximum(1.,np.sqrt(np.maximum(0,np.diag(M))))))@W
 y,V=eig(A);o=np.argsort(y.real)[:r-off];assert np.max(abs(y[o].imag))<.01
 B=W@V[:,o].real
 if off:B=np.column_stack([np.eye(len(S))[:,0],B])
 B/=np.sqrt(np.diag(B.T@S@B))
 B*=np.where(np.diag(S[:r]@B)<0,-1,1)
 b=z[:,None]*B
 F=C@b[:r];F[sel]+=b[r:]
 F*=np.linalg.norm(C,axis=0)/np.linalg.norm(F,axis=0)
 return F,np.diag(B.T@H@B)
def fitexc(n,p):
 t=time.time();v,sp,c,_,_=operators_setup()
 with Pool(p) as pool:b=pool.map(fitpart,range(n),chunksize=1)
 out={}
 for k,C in c.items():
  g=np.array([z[k][0] for z in b]);sel=b[0][k][1]
  u,y=update(g.sum(0),sel,C,k)
  h,_=update(g[::2].sum(0),sel,C,k,1.e-5)
  out[k]=np.stack([u,C,h]);print(k,len(g[0,0]),y.round(6),flush=True)
 np.savez_compressed(name('exc'),**out,n=n,mass=ref)
 print('training seconds',time.time()-t)
def test():
 v,sp,c,h,hc=operators_setup()
 a=data(199,v);w=a['w'];w=w/w.sum()
 print('weight, e, sd',1/(w@w),w@a['e'],np.sqrt(w@(a['e']-w@a['e'])**2))
 for b,y in [(sp,c),(h,hc)]:
  if b is None:continue
  t=time.time()
  for k,F,D in act(b,a):
   f=F@y[k];d=D@y[k];print(k,f.shape,np.linalg.norm(f)/(len(f)*f.shape[1])**.5)
  print('time',time.time()-t)
if __name__=='__main__':
 if sys.argv[3]=='test':test()
 else:fitexc(*map(int,sys.argv[3:]))
