"""Complete angular polynomials for grades sum_i(ell_i+1) <= 13.
No fitted directions, radial filters or specially transformed zero mode.
"""
import ctypes as ct, numpy as np, json, time, sys, hashlib
from pathlib import Path
from multiprocessing import Pool
from scipy.special import roots_legendre,sph_harm_y
from scipy import linalg as la
from functools import lru_cache
from collections import Counter
from angular_check import files,expected,base
from report import out,get,fn
here=Path(__file__).resolve().parent
cache=here/'cache'
lib=ct.CDLL(str(base/'spectroscopy/_power.so'))
lib.angular.argtypes=[ct.c_int]*4+[ct.c_void_p]*9
lib.angular.restype=None
@lru_cache(None)
def angular(ell):
    z,w=roots_legendre(13)
    a,b=np.arccos(z)[:,None],np.arange(25)[None,:]*(2*np.pi/25)
    Y=sph_harm_y(ell,np.arange(ell+1)[:,None,None],a,b)
    V=[Y[0].real]
    for x in Y[1:]:V.extend([np.sqrt(2)*x.real,np.sqrt(2)*x.imag])
    return np.array(V).reshape(2*ell+1,-1),np.repeat(w,25)*(2*np.pi/25)
@lru_cache(None)
def gaunt(a,b,c):
    Y,w=angular(a);U,_=angular(b);V,_=angular(c)
    return np.einsum("im,jm,km,m->ijk",Y,U,V,w,optimize=True)
def extra(J,ells,n):
    # Complete the triple products omitted from the legacy angular tables.
    assert len(ells)==3
    rows=[]
    for i,j,k in [(0,1,2),(0,2,1),(1,2,0)]:
        a,b,c=[ells[t] for t in (i,j,k)]
        for l in range(abs(a-b),a+b+1,2):
            if not abs(l-c)<=J<=l+c:continue
            T=np.einsum('abk,kcd->abcd',gaunt(a,b,l),gaunt(l,c,J),optimize=True)
            T=T.transpose(*np.argsort([i,j,k]),3)
            if ells[0]==ells[1]:T=.5*(T+T.swapaxes(0,1))
            for A in rows:T-=A*np.vdot(T,A)/(2*J+1)
            if la.norm(T)<1e-10:continue
            rows.append(T*(np.sqrt(2*J+1)/la.norm(T)))
            if len(rows)==n:return rows
    raise ValueError((J,ells,'incomplete harmonic coupling'))
def triple(ells,A,u,v):
    a,b,c=[slice(l*l,(l+1)**2) for l in ells]
    def action(x,y,z):
        return ((x[:,:,None]*y[:,None,:]).reshape(len(x),-1)@A.reshape(x.shape[1]*y.shape[1],-1)).reshape(len(x),z.shape[1],-1)
    W=action(u[:,a],u[:,b],u[:,c])
    D=action(v[:,a],u[:,b],u[:,c])+action(u[:,a],v[:,b],u[:,c])
    # All required repeated pairs are spin 1 coupled to a traceless rank-2 tensor.
    if ells[0]==ells[1]:assert abs(A.trace(axis1=0,axis2=1)).max()<1.e-10
    return np.einsum('nij,ni->nj',W,u[:,c]),np.einsum('nij,ni->nj',W,v[:,c])+np.einsum('nij,ni->nj',D,u[:,c])
class Space:
    def __init__(self,G=13):
        assert G<=13
        ell=np.sqrt(np.arange(100)).astype(int)
        q=ell*(ell+1)/9;A=1+q/16
        self.sd=np.sqrt(.5*A/np.sqrt(A*(q+.25)))
        self.lap=A/self.sd**2
        self.groups=[];self.cost={}
        reps=expected(25)
        for idx,f in enumerate(files):
            data=np.load(f)
            table=[np.ascontiguousarray(data[k]) for k in ('mon','ptr','ind','v')]
            lookup=json.loads(str(data['ch']))
            by_spin={}
            for J in (range(4) if idx==0 else range(4,7)):
                entries=[(tuple(m),i) for m,i in lookup[str(J)] if sum(m)+len(m)<=G]
                chosen=Counter(m for m,i in entries)
                assert not chosen-reps[J]
                for m,n in (reps[J]-chosen).items():
                    if sum(m)+len(m)<=G:entries.extend((m,a) for a in extra(J,m,n))
                meta=[]
                for parity in range(2):
                    rows=[(b,p,sum(m)+len(m)+p) for b,(m,i) in enumerate(entries)
                        for p in range((len(m)+parity)%2,G-sum(m)-len(m)+1,2)]
                    key=str(J)+str(parity)
                    b,p,cost=np.asarray(rows,dtype=int).T
                    self.cost[key]=cost
                    meta.append((key,b,p))
                by_spin[J]=(entries,meta)
            self.groups.append((table,tuple(data['shape']),by_spin))
        self.G=G
    def vals(self,x,h,e):
        B=len(x)
        u=np.ascontiguousarray(x[:,:100]/self.sd);v=np.ascontiguousarray(h[:,:100]/self.sd)
        z=u[:,0];a=v[:,0]
        q=[np.ones(B),z];d=[np.zeros(B),a]
        for k in range(2,self.G+1):
            d.append((a*q[-1]+z*d[-1]-np.sqrt(k-1)*(d[-2]+self.lap[0]*q[-2]))/np.sqrt(k))
            q.append((z*q[-1]-np.sqrt(k-1)*q[-2])/np.sqrt(k))
        Q=np.array(q).T;D=np.array(d).T
        for tab,(nc,nt),spins in self.groups:
            f=np.empty((B,nc));r=np.empty_like(f)
            fields=tab+[u,v,self.lap,f,r]
            lib.angular(B,100,nt,nc,*[a.ctypes.data for a in fields])
            for J,(entries,meta) in spins.items():
                F=[];H=[]
                for modes,j in entries:
                    if isinstance(j,int):y,t=f[:,j:j+2*J+1],r[:,j:j+2*J+1]
                    else:y,t=triple(modes,j,u,v)
                    F.append(y);H.append(t)
                F=np.stack(F,2);H=np.stack(H,2)
                for key,b,p in meta:
                    V=F[:,:,b]*Q[:,None,p]
                    T=H[:,:,b]*Q[:,None,p]+F[:,:,b]*D[:,None,p]+e[:,None,None]*V
                    yield key,V,T
def init(grade):
    global space,digest
    space=Space(grade)
    digest=hashlib.sha256((out/(fn+'.npz')).read_bytes()).hexdigest()
def block(x,h,e,w):
    answer={}
    for key,Y,T in space.vals(x,h,e):
        n=Y.shape[1];C=np.concatenate([Y,T],2).reshape(-1,2*Y.shape[-1])
        m=Y.shape[2];M=C.T@(C*np.repeat(w/n,n)[:,None])
        answer[key]=np.stack((M[:m,:m],M[:m,m:],M[m:,m:]))
    return answer
def verify():
    from importlib.util import spec_from_file_location,module_from_spec
    s=spec_from_file_location("rotation",base/'spectroscopy/tilt.py')
    rot=module_from_spec(s);s.loader.exec_module(rot)
    rng=np.random.default_rng(840)
    def sample():
        x=rng.normal(size=100)
        return np.stack([x,rot.rotate(x,9,.711),-x])
    error=0.
    for key,F,H in space.vals(sample(),sample(),np.ones(3)):
        j,t=map(int,key)
        for Y in (F,H):
            np.testing.assert_allclose(Y[0]*(-1)**t,Y[2],atol=1e-9)
            v=np.pad(Y[0],((j*j,0),(0,0)))
            w=np.column_stack([rot.rotate(q,j,.711)[j*j:] for q in v.T])
            error=max(error,np.max(abs(w-Y[1])/(1+abs(w))))
    print('rotation error',error,flush=True)
    assert error<1.e-8
