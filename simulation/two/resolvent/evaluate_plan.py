"""Algebraic fusion of filtered insertions for contraction only."""
from extend import grid,repeat,ct,np,root
dll=ct.CDLL(str(root/'_amplitude.so'))
dll.amplitude_group.argtypes=[ct.c_int]*6+[ct.c_double]+[ct.c_void_p]*8
dll.amplitude_group.restype=None
class Plan:
    def __init__(self,tn):
        m=tn.m;self.m=m;G={}
        co=np.stack([tn.a,tn.b-tn.a],axis=1)
        self.radial=co[:m.L+1].copy()
        for sp,coef in zip(tn.s,co[m.L+1:]):
            G.setdefault((sp['L'],sp['t'],sp.get('power',0),sp['kind']),[]).append((sp,coef))
        self.terms=[]
        for (L,t,power,kind),terms in G.items():
            n=(L+1)**2;M=max(L,max(sp.get('K',-1) for sp,coef in terms))
            f=m.b.F[:n]*np.exp(-t*(m.w[:n]-.5))*(2*m.w[:n])**power
            c=(.5*f*f/m.a[:n]).sum()/m.area
            d=max(sp.get('deg',4) for sp,_ in terms)
            local=np.zeros((d+1,2));km=np.full(d+1,-1,dtype=np.int32)
            S=np.zeros((d+1,(M+1)**2,2));deg=0
            for sp,coef in terms:
                k=sp.get('deg',4);K=sp.get('K',-1)
                deg=max(deg,k*L+max(0,K))
                if K<0:local[k]+=coef;continue
                l=np.arange(K+1);u=l*(l+1)/m.R**2;w=np.sqrt((u+.25)*(1+u/16))
                a=(1+u/16)**sp.get('ka',-1)*np.exp(-sp['s']*(w-.5))*(2*w)**sp.get('kp',0)
                if 'shell' in sp:a=(l==sp['shell']).astype(float)
                km[k]=max(km[k],K)
                S[k,:(K+1)**2]+=repeat(a)[:,None]*coef
            g=(deg+2)//4;assert (4*g+1)>=deg
            z,weight=grid(m.R,g,M)
            keep=[np.ascontiguousarray(z1) for z1 in (z,weight,f,km,local,S)]
            self.terms.append(((L,g,M,d,c),keep))
    def parts(self,x):
        m=self.m;x=np.ascontiguousarray(x,dtype=float)
        assert x.ndim==2 and x.shape[1]==m.n
        q=np.add.reduceat(x*x,np.arange(m.L+1)**2,axis=1)
        q-=(2*np.arange(m.L+1)+1)*.5/m.a[np.arange(m.L+1)**2]
        parts=np.ascontiguousarray(q@self.radial)
        for args,fields in self.terms:
            dll.amplitude_group(len(x),m.n,*args,*[a.ctypes.data for a in fields],x.ctypes.data,parts.ctypes.data)
        return parts.T
