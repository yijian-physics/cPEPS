"""Even, x-translation invariant and half-y-periodic trace. No CFT spectrum required."""
from quality import *
from scipy.special import logsumexp
mixlib=ct.CDLL(str(root/'mix.so'));mixlib.mix.argtypes=[ct.c_int]*4+[ct.c_void_p]*10;mixlib.mix.restype=None
def mixw(z,forces,cs,sn,ix,g,sd,left,right,dev,w,h,shift,det,old,S):
    N,B,n=forces.shape
    assert N%S==0
    x=np.ascontiguousarray(z[:,:,:n]);f=forces;ix=ix[:n]
    cs=cs[:,:n];sn=sn[:,:n]
    y=x*cs+x[:,:,ix]*sn;gy=f*cs+f[:,:,ix]*sn
    a=np.array(left)[:,:n];b=np.array(right)[:,:n]
    c=-shift*np.tanh(np.arange(N-1,0,-1)[:,None]*h*w[:n]*1.7)
    d=.5*(np.array(dev)[:,:n]*c)**2
    Q=.5*(1.-g[:n]**-2)/sd[:,:n]**2
    out=np.zeros((S,B))
    args=[np.ascontiguousarray(v) for v in (x,y,f,gy,a,b,c,d,Q,out)]
    mixlib.mix(N,B,n,S,*[v.ctypes.data for v in args])
    logw=det+np.log(g[:n]).sum()-out[0]
    assert np.max(abs(logw-old))<1.e-8,np.max(abs(logw-old))
    return det+np.log(g[:n]).sum()+np.log(S)-logsumexp(out,axis=0)
class Drift:
 def __init__(self,m):
    b=read(m.i,0);self.m=m
    k=round(1.87*m.R)
    self.n=n=np.searchsorted(m.n2,2*k*k,side='right')
    q=b[:-4]
    self.q=2*q[m.si[:n]] if len(q)==m.p else 2*np.interp(m.n2[:n],Model(m.i).sh,q)
    self.op=[(m.plan(dict(t=t,d=4,L=l)),c) for t,l,c in [(.055,k,sum(b[-4:-2])),(.416,round(1.36*m.R),sum(b[-2:]))]]
 def __call__(self,x):
    y=x*self.q
    for p,c in self.op:y[:,p[1][2]]+=c*self.m.op(x,p)[2]
    return y
def trace(m,N,T,B,rng,d,st=2,scale=.94):
    # Rotate one direction continuously in the product Fourier basis. Include discrete parity and y half translation.
    h=T/N;rr=m.w;z=np.arange(m.n)
    i,j=np.divmod(m.order,2*m.W+1);k=(i+1)//2;l=(j+1)//2
    partner=np.where(i==0,0,np.where(i%2==1,1,-1));ix=m.ix[i+partner,j]
    assert B%4==0
    theta=2*np.pi*(np.arange(B)//4+rng.random(B))/(B//4)
    parity=np.arange(B)%2;hy=np.arange(B)//2%2
    ph=theta[:,None]*k
    sign=1.-2*((hy[:,None]*l+parity[:,None])%2)
    cs=np.cos(ph)*sign;sn=np.sin(ph)*sign*partner
    r=np.exp(-T*rr);den=1+r*r-2*cs*r
    sd=np.sqrt((1-r*r)/(den*2*m.a))
    scale0=1.+(.28+.22*(m.R-1.5))*np.exp(-1.4*m.q)
    scale0[d.n:]=1.
    start_sd=sd;forces=np.empty((N,B,d.n));left=[];right=[];dev=[]
    p=rng.standard_normal((N,B,m.n));y=p[0]
    ll=-.5*np.log(den).sum(1)+np.log(scale0).sum()-.5*(y*y)@(scale0**2-1)
    x=y*(sd*scale0);X=x*cs+x[:,ix]*sn;p[0]=x
    s=np.exp(-h*rr);s0=-np.expm1(-2*h*rr)
    for j0 in range(N-1):
        rem=(N-1-j0)*h
        a=np.exp(-rem*rr);b0=-np.expm1(-2*rem*rr);c0=1-(s*a)**2
        sd=np.sqrt(s0*b0/(c0*2*m.a))
        if j0%st==0:force=d(np.ascontiguousarray(x[:,:d.n]))
        forces[j0]=force;left.append(s*b0/c0);right.append(s0*a/c0);dev.append(sd)
        t=p[j0+1]
        u=-scale*force*(sd[:d.n]*np.tanh(1.7*rr[:d.n]*rem))
        ll-=np.sum((t[:,:d.n]+.5*u)*u,axis=1)
        t[:,:d.n]+=u
        t*=sd;t+=x*(s*b0/c0)+X*(s0*a/c0);x=t
    if st==1:force=d(np.ascontiguousarray(x[:,:d.n]))
    forces[-1]=force
    ll=mixw(p,forces,cs,sn,ix,scale0,start_sd,left,right,dev,rr,h,scale,-.5*np.log(den).sum(1),ll,8)
    assert hi(m.R,m.W)[2]*T>75
    v,J,lo=potential(m,p,h,True)
    vals=[]
    for stride in (1,2):
        w=cost(m,J,h*stride)
        for j in range(stride):
            action=T*(energy(m.i)-v[j::stride].mean(0))
            corr=np.minimum(w[j::stride].sum(0)+1.e-10,T*(energy(m.i)-lo)-action+1.e-10)
            vals.append(np.exp(ll+action+corr+1.e-11))
            if stride==1:raw=np.exp(ll+action)
    w=vals[0];cc=(vals[1]+vals[2])*.5
    assert np.isfinite(w).all()
    return [w.mean(),cc.mean(),raw.mean(),w.max(),np.mean(w*w),w[::2].mean(),w[1::2].mean()]
def run(i,rep,nb,N,ts,B,tag):
    m=Model(i,13);f=out/f'{tag}{i}_{rep}.npz';T=ts/100.;d=Drift(m)
    data=[];tt=time.time();seed=529120000+11000*i+rep*700
    if f.exists():
        z=np.load(f);assert z['seed']==seed and z['N']==N and z['T']==T and z['B']==B
        data=list(z['data'])
    for j in range(len(data),nb):
        data.append(trace(m,N,T,B,np.random.default_rng(seed+j),d))
        if (j+1)%4==0 or j+1==nb:
            save(f,seed=seed,i=i,N=N,T=T,data=data,B=B)
            q=np.array(data);w=q[:,0]
            print(i,j+1,round(time.time()-tt,1),np.round(q.mean(0)[:3],5),'err',round(w.std()/np.sqrt(len(w)),4),'ess',round(w.mean()**2/np.mean(q[:,4]),3),'max',round(max(q[:,3]),1),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:7]),sys.argv[7])
