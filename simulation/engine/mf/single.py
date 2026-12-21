from features import *
import kernels as ke, perturb as pt
lib=ct.CDLL(str(here/'_single.so'))
ptr=ct.c_void_p;I=ct.c_int;D=ct.c_double
lib.makesite.argtypes=[I]*4+[ptr]*4+[D]*2
lib.makesite.restype=ptr;lib.free_site.argtypes=[ptr]
lib.compute.argtypes=[I]*4+[ptr]*6+[D]+[ptr]*3
lib.compute.restype=None
def arr(v):return np.ascontiguousarray(v,dtype=np.float64)
def start(n=20,cut=21,tol=2e-8,edges=(.0013,10.5),L=72,cap=72,theta=None):
 global m,sites,storage,bank,counts,base,averages
 if 'sites' in globals():
  for a in sites:lib.free_site(a)
 m=physical() if L==72 else Extended(300,L,dict(R=3.,physical_r=.32515080056693885))
 assert theta is not None
 ts,f,out,averages=ke.evaluate(m,theta,n,cut,edges,tol)
 sites=[];storage=[]
 caps=np.array([0,L,min(2*L,cap),min(3*L,cap),min(4*L,cap),L],np.int32)
 for a,t in enumerate(ts):
  ll=int(np.sum(f[:,a]>0)-1)
  band=np.minimum(caps,np.arange(6)*ll).astype(np.int32)
  deg=max(np.arange(6)*ll+band)
  G=(deg+2)//4;M=max(band);P=4*(G+1)
  assert M<P//2 and G<320
  z,w=pt.polar(m.R,G,M);w=w*((4*G+4)/P)
  ff=pt.repeat(f[:,a]);C=(.5*ff*ff/m.a).sum()/m.area;H=(m.A*ff*ff).sum()/m.area
  sites.append(lib.makesite(ll,G,M,P,band.ctypes.data,*pt.pointers(z,w,ff),C,H))
  storage.extend([z,w,ff])
 nums=[];data=[];addr=[]
 for K,J,_ in out:
  keys=sorted(set(K)|set(J));nums.append(len(keys))
  for p,q in keys:
   h=min((1 if q==0 else caps[q]+1),caps[p]+1)
   if q==p==5:h=L+1
   data.extend([p,q,h])
   for arrays in (K,J):
    if (p,q) not in arrays:addr.append(0);continue
    v=arr(arrays[p,q][:h])
    assert v.shape==(h,n if p>1 else 1,n if q>1 else 1)
    storage.append(v);addr.append(v.ctypes.data)
 bank=[caps,np.array(sites,np.uintp),np.array(nums+data,np.int32),np.array(addr,np.uintp),arr(m.w),arr(np.sqrt(m.A))]
 base=[L,n,max(caps)]+[a.ctypes.data for a in bank]+[np.sqrt(m.area)]
def evalall(x):
 x=arr(x);assert len(x)%8==0 and x.shape[1]==m.n
 v=np.empty((len(x),8));z=np.empty((len(x),4,m.n))
 lib.compute(len(x),*base,*pt.pointers(x,v,z))
 return v[:,:4],v[:,4:],z
