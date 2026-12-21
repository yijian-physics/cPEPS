from core import *
def read(i,u):return np.load(inp/'proposal.npz')['q']
def energy(i):return -.835
def specs(m,u):return [dict(d=4,t=t,L=l) for t,l in zip([.015,.09,.28,.75],[12,12,12,8])]
class Flow:
 def __init__(self,m,y,band=4):
    self.m=m;self.n=n=np.searchsorted(m.n2,(round(band*m.R/2))**2*2,side='right')
    self.q=(2*y[:m.p][m.si[:n]]).copy()
    self.terms=[]
    for r,c,l in zip(specs(m,0),y[m.p:],[band,band,3,2.3]):
        p=m.plan(dict(r,L=min(r['L'],round(l*m.R/2))))
        self.terms.append((p,c))
 def grad(self,x):
    v=x*self.q
    for p,c in self.terms:
        v[:,p[1][2]]+=c*self.m.op(x,p)[2]
    return v
 def draw(self,rng,B,steps=18,dur=4.,infl=0):
    m=self.m;n=self.n
    a=np.sqrt(2*m.a[:n]);g=np.ones(n);g[0]=1.42;g[1:5]=1.10
    x=rng.standard_normal((B,m.n))/np.sqrt(2*m.a)
    z=x[:,:n]*a;p=rng.standard_normal(z.shape)
    ll=np.log(g).sum()+.5*np.sum(z*z+p*p,axis=1)
    z*=g
    h=dur/steps;c=np.cos(h);s=np.sin(h)
    for j in range(steps+1):
        t=j/steps
        f=(g**-2-1)*z
        if j:f=(1-t)*f+2*t*self.grad(z/a)/a
        # Bound the increment in whitened coordinates, once per combined kick.
        dp=f*(h if 0<j<steps else .5*h)
        length=np.linalg.norm(dp,axis=1)
        if not np.isfinite(length).all():raise FloatingPointError("Nonfinite guide increment")
        limit=np.sqrt(n)
        idx=length>limit
        if idx.any():dp[idx]*=(limit/length[idx])[:,None]
        p-=dp
        if j<steps:z,p=c*z+s*p,c*p-s*z
    x[:,:n]=z/a;ll-=.5*np.sum(z*z+p*p,axis=1)
    if infl:
        g=1.+infl*np.exp(-1.2*m.q[:21])
        ll+=np.log(g).sum()-(x[:,:21]**2)@((g*g-1)*m.a[:21]);x[:,:21]*=g
    return x,ll
def high(m):
    a=0.;logerr=0.;ek=0.
    for n in range(m.W+1,1025):
        q=np.pi*(n*n+np.arange(n+1)**2)/m.R**2;A=1+q/16
        alpha=np.sqrt((q+.25)/A);beta=4-sum(c/(q+u) for c,u in zip(m.res,m.poles))
        mult=np.full(len(q),8.);mult[[0,-1]]=4.
        a+=mult@((.5/beta-.5/alpha)/A**2)
        logerr-=.5*mult@np.log1p(-((beta-alpha)/(beta+alpha))**2)
        ek+=.25*mult@(A*(beta-alpha)**2/beta)
    return a/m.area,np.sqrt(logerr),ek
lib=ct.CDLL(str(root/'moment.so'));lib.moments.argtypes=[vp]+3*[ct.c_int]+[ct.c_double]+[vp]*5;lib.moments.restype=None
def moments(m,x,z=None):
    shape=x.shape[:-1];y=np.empty(shape+(8,));l=2*m.W+1;M=((6*m.W+4)//4)*4
    a=Ygrid(M,l);ix=np.ascontiguousarray(m.ix,np.int32);v=np.ascontiguousarray(x,float);w=None if z is None else np.ascontiguousarray(z,float)
    assert v.shape[-1]==m.n
    lib.moments(blas.scipy_cblas_dgemm,y.size//8,l,M,m.area,a.ctypes.data,ix.ctypes.data,v.ctypes.data,None if w is None else w.ctypes.data,y.ctypes.data)
    return np.moveaxis(y,-1,0)
@functools.lru_cache(None)
def hi(R,L):
    # Sum the exterior of the retained square in max-norm rings, then a convergent integral test.
    a=0.
    for j in range(L+1,1025):
        q=np.pi*(j*j+np.arange(j+1)**2)/R**2;A=1+q/16
        z=.5/(A*np.sqrt(A*(q+.25)))
        a+=8*z.sum()-4*(z[0]+z[-1])
    a+=128*R**4/(np.pi**2*1024**2)
    k=(L+1)**2*np.pi/R**2;A=1+k/16;W=np.sqrt(A*(k+.25))
    return a/(4*np.pi*R**2)+1.e-12,.5/A/W*(1+1.e-12),W*(1-1.e-12)
def potential(m,X,h,trace=False):
    c,d,W=hi(m.R,m.W);a=m.r-29*m.C;b=58/6
    x2,x4,x6,_,_,_,u,_=moments(m,X*m.F)
    V=a/2*x2+b/4*x4+m.area*(-m.r*m.C/2+58*m.C**2/8)
    # Only the high-momentum part of the mean gradient acts on the integrated field.
    J=b*b*np.maximum(0.,u)+c*(a*a*m.area+6*a*b*x2+9*b*b*x4)+18*b*b*c*c*x2+6*b*b*c**3*m.area+1.e-10*(m.area+x6)
    C=m.C+c;floor=m.area*(-m.r*C/2+58*C*C/8-1.5*min(m.r-29*C,0.)**2/58)
    return V,J,floor
def cost(m,J,h):
    c,d,W=hi(m.R,m.W)
    dn=h*d/np.tanh(h*W/2);k=dn*(29*(m.C+c)-m.r);assert k<1
    return .5*h*dn/(1-k)*J
def tail(m,x,z,rng):
    c,d,W=hi(m.R,m.W)
    def part(f,damper):
        a=m.r-29*((f*f)@(.5/m.a))/m.area;b=58/6
        x2,x4,x6,z2,zx2,zx4,U,T=moments(m,x*f,z*f);r=c*damper**2
        v1=b*b*np.maximum(U,0.);v2=2*r*(.25*a*a*m.area+1.5*a*b*x2+2.25*b*b*x4)
        v3=6*r*r*b*b*x2;v4=24*r**3*(b/4)**2*m.area
        dz=9*b*b*np.maximum(T,0.)+18*r*b*b*zx2+6*r*r*b*b*z2
        return d*np.array([v1+v2+v3+v4,3*v1+9*v2+27*v3+81*v4,dz])
    v,v4,_=part(m.F,1.)
    t=rng.exponential(size=len(x))/W
    w,w4,dw=part(m.F*np.exp(-t[:,None]*m.w),np.exp(-t*W))
    return v,w/W**2,v4*w4/W**2,dw/W**2
class Driving:
    def __init__(self,m):
        q=read(m.i,0);base=Model(m.i);self.m=m
        self.n=n=np.searchsorted(m.n2,2*round(2.7*m.R)**2,side='right')
        self.q=2*np.interp(m.n2[:n],base.sh,q[:-4])
        self.terms=[(m.plan(dict(t=t,d=4,L=round(l*m.R))),w) for t,l,w in zip([.015,.09,.28,.75],[2.7,2.5,1.75,1.3],q[-4:])]
    def grad(self,x):
        b=x*self.q
        for p,w in self.terms:b[:,p[1][2]]+=w*self.m.op(x,p)[2]
        return b
def arm(m,guide,X,rng,T,N):
    B=len(X);h=T/N;t=np.sort(rng.random(2)*h)
    dt=np.diff(np.r_[0.,(np.arange(N)[:,None]*h+t).ravel(),T])
    lr=np.zeros(B);v=np.empty((2*N,B));cor=np.zeros_like(v)
    assert N%2==0
    chosen=set(np.arange(4)+rng.integers(N//2,size=4)*4)
    n=guide.n;x=X
    for j,u in enumerate(dt):
        r=np.exp(-u*m.w);sd=np.sqrt(-np.expm1(-2*u*m.w)/(2*m.a))
        if j%2==0:force=guide.grad(np.ascontiguousarray(x[:,:n]))
        z=rng.standard_normal(x.shape);dr=-.96*force*sd[:n]
        lr-=np.sum((z[:,:n]+.5*dr)*dr,axis=1);z[:,:n]+=dr
        x=r*x+z*sd
        if j<2*N:
            if j in chosen:
                v[j],J,lo=potential(m,x,h);cor[j]=J*(N//2)
            else:v[j]=m.V(x)
    direction=1 if rng.random()<.5 else -1
    f=lambda a:a.reshape(N,2,B).transpose(1,0,2)[::direction]
    return x,lr,f(v),f(cor),lo
def combine(m,K,v,Q,lo,T,U,ref):
    h=T/(2*v.shape[1]);a,b=.5*T*(v.mean(1)-ref)
    c,d,W=hi(m.R,m.W);hd=h*d*(1+1/np.tanh(h*W/2));den=1-hd*(29*(m.C+c)-m.r)
    assert den>0
    corr=.5*h*hd/den*Q.sum(1)
    M=len(U)//K;ii,jj=np.triu_indices(K,1)
    def both(y):
        z=y.reshape(M,K)
        return z[:,ii]+z[:,jj]
    aa=both(a);bb=both(b)
    lower=.5*(np.exp(-aa)*(1+aa-bb)+np.exp(-bb)*(1+bb-aa))
    split=np.exp(-.5*(aa+bb))
    huge=both((v.max(axis=(0,1))>280).astype(float))>0.
    upper=np.exp(np.where(huge,-T*(lo-ref),-.5*(aa+bb)+.5*both(corr[0]+corr[1])))
    assert np.isfinite(upper).all() and np.all(upper+1.e-11>=lower)
    z=U.reshape(M,K);p=z[:,ii]*z[:,jj]
    return np.stack([np.where(p>=0,upper,lower)*p,np.where(p>=0,lower,upper)*p,split*p,split*abs(p),(upper-split)*abs(p)]).mean(2)
