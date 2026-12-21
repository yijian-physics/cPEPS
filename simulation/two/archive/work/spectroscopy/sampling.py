from vacuum import *
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander
lib=ct.CDLL(str(root/'_fused.so'))
lib.group.argtypes=[ct.c_int]*6+[ct.c_double]*2+[ct.c_void_p]*10
lib.group.restype=None
class Fast(Vacuum):
 def __init__(self,i):
    super().__init__(i)
    m=self.m;self.rad=self.b[:m.L+1]-self.a[:m.L+1];self.terms=[]
    for (L,g,M,deg,c),(_,_,f,cut,loc,S) in self.plan.terms:
        H=np.minimum((np.arange(deg+1)-1)*L,cut+L)
        H[cut<0]=-1
        nm=max(M,max(H))
        k=np.zeros((deg+1,(nm+1)**2));k[:,:S.shape[1]]=S[:,:,1]
        hh=np.zeros_like(k)
        af=f*f*m.A[:len(f)];d=af.sum()/m.area
        for l in np.where(cut>=0)[0]:
            u=cut[l];v=H[l]
            g=max(g,((l-1)*L+v+2)//4)
            y,wt=roots_legendre((L+u+v)//2+1)
            P=legvander(y,max(L,u,v));w=(2*np.arange(P.shape[1])+1)/m.area
            j=P[:,:u+1]@(k[l,np.arange(u+1)**2]*w[:u+1]);t=P[:,:L+1]@(af[np.arange(L+1)**2]*w[:L+1])
            hh[l,:(v+1)**2]=repeat((wt*t*j*m.area/2)@P[:,:v+1])
        polar,wt=grid(m.R,g,nm)
        fields=polar,wt,f,np.array([cut,H],np.int32).T,loc[:,1],k,hh
        self.terms.append(((L,int(g),int(nm),deg,float(c),float(d)),[np.ascontiguousarray(a) for a in fields]))
    assert not np.any(self.a[m.L+1+4:])
    self.guide=Proposal(self)
 def eval(self,x):
    m=self.m;B=len(x)
    x=np.ascontiguousarray(x)
    u,ea,za=m.calc(x,m.feats(x,self.s[:4],'d'),self.a[:m.L+1+4])
    q=np.add.reduceat(x*x,np.arange(m.L+1)**2,axis=1)
    q-=(2*np.arange(m.L+1)+1)*.5/m.a[np.arange(m.L+1)**2]
    out=np.zeros((B,2));grad=2*x*self.rad[m.l]
    out[:,0]=q@self.rad
    out[:,1]=np.dot(self.rad,(2*np.arange(m.L+1)+1)*m.A[np.arange(m.L+1)**2])
    for args,fields in self.terms:
        lib.group(B,m.n,*args,*[v.ctypes.data for v in fields],x.ctypes.data,out.ctypes.data,grad.ctypes.data)
    drift=out[:,1]-np.einsum('ij,ij,j->i',x,grad,m.w)
    f,p,d=self.guard(out[:,0])
    z=grad*np.sqrt(m.A)
    total=za+p[:,None]*z
    el=ea+p*(drift-np.einsum('ij,ij->i',za,z))+.5*(d-p**2)*np.einsum('ij,ij->i',z,z)
    return u+f,el,total
 def reference(self,x):
    m=self.m;fe=m.feats(x,self.s,'d')
    u,ea,za=m.calc(x,fe,self.a)
    b,eb,zb=m.calc(x,fe,self.b-self.a)
    f,p,d=self.guard(b)
    return u+f,ea+p*(eb-(za*zb).sum(1))+.5*(d+p-p**2)*(zb**2).sum(1),za+p[:,None]*zb
 def sample(self,rng,B,P=18,steps=22,dur=5.,inflated=False):
    m=self.m
    X,logw=self.guide.draw(rng,B,steps,dur)
    if inflated:
        g=np.array([1.23,1.12,1.12,1.12]+[1.045]*5)
        logw+=np.sum(np.log(g))-X[:,:9]**2@((g*g-1)*m.a[:9])
        X[:,:9]*=g
    a=self.sigma
    y=X+a*rng.standard_normal(X.shape);u,e,z=self.eval(y)
    yy=X+a*rng.standard_normal(X.shape)
    bra=self.U(yy)
    ll=logw-u-bra-.5*((y*y+yy*yy-2*X*X)@m.a)
    e+=m.b.energy(X)+.5*((X*X-y*y)@(m.w*m.a))
    # Conditional physical interaction in the exact pole tail. All common energy
    # constants cancel from gaps, including the kinetic energy of the pole tail.
    delta=self.delta
    e+=.5*m.r*m.area*delta+14.5*delta*((X*X)@(m.b.F**2)-m.area*m.b.wick)+7.25*m.area*delta**2
    N=(P+1)**2
    assert N<=m.n
    h=y[:,:N]*m.w[:N]+z[:,:N]*np.sqrt(m.A[:N])
    return X[:,:N].copy(),h.copy(),ll,e
def verify(i):
    v=Fast(i);m=v.m
    rng=np.random.default_rng(i+99000)
    x=m.draw(rng,33);x[:8]*=1.65
    t=time.time();u,e,z=v.eval(x);t1=time.time();a,b,c=v.reference(x)
    errs=np.array([np.max(abs(f-g)) for f,g in zip((u,e,z),(a,b,c))]);print(i,errs,'times',t1-t,time.time()-t1,flush=True)
    assert max(errs)<1e-6
    t=time.time();x,h,ll,e=v.sample(rng,256);w=np.exp(ll);w/=w.mean()
    print(i,round((time.time()-t)/.256,3),'ms/field',1/np.mean(w*w),np.mean(w*e),np.mean(w*(e-np.mean(w*e))**2),np.mean(w*x[:,0]*h[:,0]),flush=True)
if __name__=='__main__':
 for i in [150,200,250,300]:verify(i)
