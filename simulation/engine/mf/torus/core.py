import os,json,sys,hashlib,time,functools,csv
from pathlib import Path
import scipy, numpy as np, ctypes as ct
from scipy.signal import fftconvolve
root=Path(__file__).resolve().parent
out=root/'out';inp=root/'input';cache=root/'cache'
for a in (out,cache,root/'logs'):a.mkdir(exist_ok=True)
def save(f,**kw):
    tmp=str(f)+'.tmp%d.npz'%os.getpid()
    np.savez(tmp,**kw);os.replace(tmp,f)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def output(f,rows):
    with open(out/f,'w',newline='') as t:
        w=csv.DictWriter(t,list(rows[0]));w.writeheader();w.writerows(rows)
so=ct.CDLL(str(root/'fast.so'))
blas=ct.CDLL(str(next((Path(scipy.__file__).parents[1]/'scipy.libs').glob('*openblas*'))))
vp=ct.c_void_p
so.eval_layer.argtypes=[vp]+[ct.c_int]*7+[ct.c_double]*3+[vp]*8
so.eval_layer.restype=None
def axis(K):return (np.arange(2*K+1)+1)//2
def norm2(K):
    a=axis(K)**2
    return (a[:,None]+a).ravel()
@functools.lru_cache(None)
def Ygrid(M,n):
    z=np.arange(n)[:,None];t=((z+1)//2)*np.arange(M)*(2*np.pi/M)
    y=np.where(z%2,np.cos(t),np.sin(t))*np.sqrt(2);y[0]=1
    return np.ascontiguousarray(y)
def filterk(r,q):
    a=1+q/16;w=np.sqrt((q+.25)*a)
    return a**r.get('ka',-1)*np.exp(-r['s']*(w-.5))*(2*w)**r.get('kp',0)
class Model:
 def __init__(self,i,W=None):
    s=np.load(inp/f't{i}.npz');self.i=i;self.R=R=i/100
    self.W=W=round(6*R) if W is None else W
    self.area=4*np.pi*R**2
    self.mass=.2188
    self.dr=float(s['dr']);self.r=self.mass+58*self.dr
    self.res=s['res'].copy();self.res[-1]=31.5-sum(self.res[:-1]);self.poles=s['poles']
    assert min(self.res)>0 and min(self.poles)>0 and max(self.poles)<=16.00000001
    n=(2*W+1)**2;self.n=n
    m=norm2(W);self.order=np.argsort(m,kind='stable');self.ix=np.argsort(self.order).reshape(2*W+1,-1)
    self.n2=m[self.order];self.q=np.pi*self.n2/R**2
    self.A=1+self.q/16;self.F=1/self.A;self.a=np.sqrt((self.q+.25)/self.A);self.w=self.A*self.a;self.sa=np.sqrt(self.A)
    self.C=(.5/self.a)@(self.F**2)/self.area
    self.sh,self.ind,self.si,self.cnt=np.unique(self.n2,return_index=True,return_inverse=True,return_counts=True);self.p=len(self.sh)
    self.f0=dict(t=0.,d=4,L=W)
    if W==6*R:
        assert np.array_equal(self.order,s['order']) and np.allclose(self.a,s['ref'],atol=1.e-13,rtol=1.e-13)
        assert np.max(abs(Ygrid(4*W+1,2*W+1)/self.area**.25-s['Y']))<2.e-12
 def plan(self,r):
    L=r['L'];l=2*L+1;d=r['d'];ix=np.ascontiguousarray(self.ix[:l,:l].ravel(),dtype=np.int32)
    f=self.F[ix]*np.exp(-r['t']*(self.w[ix]-.5))*(2*self.w[ix])**r.get('power',0.)
    C=(.5/self.a[ix])@(f*f)/self.area;D=self.A[ix]@(f*f)/self.area
    if 'K' in r:
        K=r['K'];k=2*K+1;H=min((d-1)*L,K+L);h=2*H+1
        w=filterk(r,np.pi*norm2(K)/self.R**2)
        def centered(z,b):
            ix=np.abs(np.arange(-b,b+1))*2
            return z.reshape(2*b+1,-1)[ix[:,None],ix]
        v=fftconvolve(centered(w,K),centered(f*f*self.A[ix],L),mode='full')/self.area
        j=K+L+axis(H)
        u=np.ascontiguousarray(v[j[:,None],j].ravel())
        M=max(d*L+K,(d-1)*L+H,2*max(K,L,H))+1
    else:
        M=d*L+1;k=h=0;w=u=np.zeros(1)
    if M>14:M=((M+3)//4)*4
    return (l,M,k,h,d,self.area,C,D),(Ygrid(M,max(l,k,h)),f/np.sqrt(self.area),ix,w,u)
 def op(self,x,plan,grad=True):
    arg,z=plan;b,n=x.shape;l=arg[0]
    assert x.dtype==np.float64 and x.flags.c_contiguous and n>z[2].max()
    v=np.empty((b,2));g=np.empty((b,l*l)) if grad else None
    so.eval_layer(blas.scipy_cblas_dgemm,b,n,*arg,*[a.ctypes.data for a in z],x.ctypes.data,v.ctypes.data,g.ctypes.data if grad else None)
    return v[:,0],v[:,1],g
 def V(self,x):
    return .5*self.r*((x*x)@(self.F**2)-self.C*self.area)+58/24*self.op(x,self.plan(self.f0),False)[0]
 def quadratic(self,x):
    return np.add.reduceat(x*x,self.ind,axis=1)-.5*self.cnt/self.a[self.ind]
 def features(self,x,plans):
    xx=x*self.w
    vs=self.quadratic(x);ds=-2*vs*self.w[self.ind]
    v=[vs];z=[ds];gs=[]
    for t in plans:
        ix=t[1][2];u,a,g=self.op(x,t)
        v.append(u[:,None]);z.append((a-(xx[:,ix]*g).sum(1))[:,None]);gs.append((ix,g*self.sa[ix]))
    return np.hstack(v),np.hstack(z),gs
 def calc(self,x,f,b,jac=False):
    v,d,G=f;p=self.p
    z=x*(2*self.sa*b[:p][self.si])
    for w,(ix,g) in zip(b[p:],G):z[:,ix]+=w*g
    e=d@b-.5*np.sum(z*z,axis=1)
    if not jac:return v@b,e,z
    J=d.copy();J[:,:p]-=2*np.add.reduceat(z*x*self.sa,self.ind,axis=1)
    for j,(ix,g) in enumerate(G,p):J[:,j]-=np.sum(z[:,ix]*g,axis=1)
    return v@b,e,J
