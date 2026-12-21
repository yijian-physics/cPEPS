from trial import *
from scipy.special import roots_legendre,lpmv,gammaln
from numpy.polynomial.legendre import legvander
import ctypes as ct,functools
dll=ct.CDLL(str(root/'layers.so'))
dll.layer.argtypes=[ct.c_int]*7+[ct.c_double]*2+[ct.c_void_p]*9
dll.layer.restype=None
@functools.lru_cache(maxsize=128)
def grid(R,G,M):
    assert G<128 and M<=125
    x,w=roots_legendre(2*G+1)
    area=4*np.pi*R*R
    z=np.empty(((M+1)**2,G+1))
    for m in range(M+1):
        li=np.arange(m,M+1)
        norm=np.sqrt((2*li+1)*(1+(m>0))/area)*np.exp(
                .5*(gammaln(li-m+1)-gammaln(li+m+1)))
        a=norm[:,None]*lpmv(m,li[:,None],x[:G+1])
        if m:
            z[li**2+2*m-1]=a;z[li**2+2*m]=a
        else:z[li**2]=a
    return z,w[:G+1]*(area/(2*(4*G+4)))
def repeat(a):return np.repeat(a,2*np.arange(len(a))+1)
class Extended(Model):
    def advanced(self,x,sp,f,c,d):
        L=sp['L'];N=(L+1)**2
        deg=sp['deg'];K=sp.get('K',-1)
        if K==-1:
            gg=deg*L
            H=-1;kk=hh=np.zeros(1)
        else:
            H=min((deg-1)*L,K+L)
            gg=max(deg*L+K,(deg-1)*L+H)
            l=np.arange(K+1);u=l*(l+1)/self.R**2;w=np.sqrt((u+.25)*(1+u/16))
            k=(1+u/16)**sp.get('ka',-1)*np.exp(-sp['s']*(w-.5))*(2*w)**sp.get('kp',0)
            if 'shell' in sp:k=(l==sp['shell']).astype(float)
            kk=repeat(k)
            # multipliers of K(x,y) D(x,y) by exact polynomial quadrature
            t,wt=roots_legendre((L+K+H)//2+1)
            P=legvander(t,max(K,L,H));a=np.arange(P.shape[1])
            ca=(2*a+1)/self.area
            dl=(self.A[:N]*f**2)[np.arange(L+1)**2]
            p=(P[:,:K+1]@(k*ca[:K+1]))*(P[:,:L+1]@(dl*ca[:L+1]))
            hh=repeat((wt*p*self.area/2)@P[:,:H+1])
        G=(gg+2)//4;M=max(L,K,H)
        # 2G+1 Gauss nodes integrate degree <=4G+1, 4G+4 longitudes.
        assert gg<=4*G+1
        polar,wt=grid(self.R,G,M)
        y=np.ascontiguousarray(x[:,:N]);v=np.empty(len(x));g=np.empty_like(y);lap=np.empty_like(v)
        args=[polar,wt,f,kk,hh,y,v,g,lap]
        dll.layer(len(x),L,G,M,K,H,deg,c,d,*[a.ctypes.data for a in args])
        return v,g,lap
    def basis(self,k):
        def local(t,d,l):
            return dict(kind='local',t=t,deg=d,L=min(self.L,int(np.ceil(l*self.R))))
        def pair(t,s,d,l=6,k1=4,ka=-1,kp=0):
            return dict(kind='pair',t=t,s=s,deg=d,L=min(self.L,int(np.ceil(l*self.R))),K=min(self.L,int(np.ceil(k1*self.R))),ka=ka,kp=kp)
        specs=self.make(1)
        if k>=1:
            specs+=[local(.08,6,7),local(.24,6,5),local(.57,6,3),local(1.35,6,2),
                    local(.15,8,5),local(.43,8,3),local(1.,8,2)]
        if k>=2:
            specs+=[pair(t,s,d,l,k1) for t,s,l,k1 in [(.055,.23,9,6),(.18,.32,7,5),(.36,.55,5,4),(.65,.9,3,2)] for d in (2,3)]
        if k>=3:
            specs+=[pair(t,s,d,l,k1) for t,s,l,k1 in [(.09,1,8,4),(.22,1.3,6,3),(.45,2.,4,2),(.12,.07,8,8),(.32,.13,5,5)] for d in (2,3)]
            specs+=[local(.05,4,11),local(.18,4,8),local(.47,4,5),local(1.3,4,3)]
        return specs
def verify():
    for i in (150,200):
        m=Extended(i,8);rng=np.random.default_rng(i+5891)
        x=m.draw(rng,13)
        v,g,h=m.feature(x,m.make(0)[0]);u,z,l=m.feature(x,dict(m.make(0)[0],kind='local',deg=4))
        for a,b in [(v,u),(g,z),(h,l)]:
            print('vs. original',np.max(abs(a-b)));np.testing.assert_allclose(a,b,atol=1.e-10)
        for sp in m.basis(3)[4::3]:
            v,g,h=m.feature(x,sp)
            P=np.eye(g.shape[1],m.n)*np.sqrt(m.A)
            eps=.0001
            test=np.vstack((x[0]+eps*P,x[0]-eps*P))
            U,Z,H=m.feature(test,sp)
            gu,gd=np.split(U,2);zu,zd=np.split(Z,2)
            gn=(gu-gd)/2/eps/np.sqrt(m.A[:len(P)])
            ln=(np.diag(zu-zd)@np.sqrt(m.A[:len(P)]))/4/eps
            print(sp,np.max(abs(g[0]-gn)),ln-h[0])
            np.testing.assert_allclose(g[0],gn,atol=2e-6,rtol=1e-4)
            np.testing.assert_allclose(ln,h[0],atol=2e-5,rtol=1e-4)
def driver(i):
    m=Extended(i);rng=np.random.default_rng(89425+i)
    x=m.draw(rng,12288);y=m.draw(np.random.default_rng(58891+i),16384)
    b=np.load('out/base%d_1.npz'%i)['b']
    for k in [1,2,3]:
        specs=m.basis(k);tt=time.monotonic()
        name=f'out/layer{i}_{k}.npz'
        b=fit(m,x,specs,b,nit=5,reg=3.e-7,output=name)
        print('fit time',time.monotonic()-tt,'coeffs',b,flush=True)
        print('VALID',k,list(map(float,validate(m,y,specs,b))),time.monotonic()-tt,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:verify()
    else:driver(int(sys.argv[1]))
