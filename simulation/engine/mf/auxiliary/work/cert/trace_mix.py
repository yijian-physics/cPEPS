from tail import *
class Score:
    # Low cost approximation to grad S, used exclusively as an importance proposal.
    def __init__(self,m,K=None,kind=2):
        K=min(m.L,round(m.R*5) if K is None else K)
        n=(K+1)**2
        a=np.load(root/'out'/f'base{m.id}_1.npz')['b']
        self.n=n;self.q=2*a[m.l[:n]]
        self.t=[]
        for w,t,k in ([(a[-4],.015,K),(a[-3],.09,K),(a[-2],.28,round(3*m.R)),(a[-1],.75,round(2*m.R))] if kind==4 else [(a[-4]+a[-3],.054,K),(a[-1]+a[-2],.407,round(3*m.R))]):
            k=min(K,k);N=(k+1)**2
            F=np.exp(-t*(m.w[:N]-.5))
            c=((F*m.b.F[:N])**2)@(.5/m.a[:N])/m.area
            op=Bulk(m.R,k,0.,24.)
            self.q[:N]+=w*12*(op.wick-c)*(F*m.b.F[:N])**2
            self.t.append((op,N,F,w*F))
    def __call__(self,x):
        v=x[:,:self.n]*self.q
        for op,N,F,W in self.t:
            v[:,:N]+=op(x[:,:N]*F)[1]*W
        return v
def trace_correction(m,pp,h):
    # Gaussian covariance only acts on high modes. Remove the retained part
    # of the conditional mean gradient before applying the entropy bound.
    c,d,w=hi(m.R,m.L);T=len(pp)*h
    assert w*T>75
    a=m.r-29*m.b.wick;b=58/6
    X=pp*m.b.F
    x2,x4,x6,_,_,_,high,_=moments(m,X,X)
    v=.5*a*x2+b/4*x4+m.b.constant
    J=b*b*np.maximum(high,0.)+c*(a*a*m.area+6*a*b*x2+9*b*b*x4)+18*b*b*c*c*x2+6*b*b*c**3*m.area+1e-10*(m.area+x6)
    dh=h*d/np.tanh(h*w/2)
    add=.5*dh*h*J/(1-dh*(29*c-a))+h*1e-12*(m.area+x2)
    return v,add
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
def loop(i,L,N,T,B,nb,rep,prefix='pilot',stride=3,shift=1.,seed0=843311):
    m=Extended(i,L);rng=np.random.default_rng(seed0+1000*i+rep)
    h=T/N;score=Score(m);n=score.n;eref={250:-1.2843,300:-1.806,350:-2.45,400:-3.16}[i]
    idx=np.arange(m.n);k=idx-m.l*m.l;order=(k+1)//2
    ix=idx+np.where(k==0,0,np.where(k%2,1,-1))
    sign=np.where(k%2,-1.,1.)
    rt=np.exp(-m.w*T);r=np.exp(-m.w*h);sc=1/np.sqrt(2*m.a)
    # Parameters of each OU bridge step.
    left=[];right=[];dev=[]
    for j in range(1,N):
        rem=T-j*h;a=np.exp(-m.w*rem);den=1-(r*a)**2
        left.append(r*(1-a*a)/den);right.append(a*(1-r*r)/den);dev.append(sc*np.sqrt((1-r*r)*(1-a*a)/den))
    # Changes of covariance at the seam.
    g=1.+(.38+.20*(m.R-2.5))*np.exp(-2.4*m.l*(m.l+1)/m.R**2)
    fn=root/'out'/f'{prefix}{i}_{rep}.npz'
    data=[];start=time.perf_counter()
    metadata=dict(i=i,L=L,N=N,T=T,B=B,rep=rep,seed=seed0+1000*i+rep,stride=stride,shift=shift,eref=eref)
    if fn.exists():
        d=np.load(fn);assert all(d[a]==v for a,v in metadata.items())
        data=list(d['data']);rng.bit_generator.state=json.loads(str(d['rng']))
    for a in range(len(data),nb):
        # independent Haar stratification for each sign within a block
        u=np.pi*(np.arange(B//2).repeat(2)+rng.random(B))[:,None]/(B//2)
        th=(6*u)**(1/3)
        for _ in range(6):th-=(th-np.sin(th)-u)/(1-np.cos(th))
        s=np.tile([1.,-1.],B//2)[:,None]
        cs=np.cos(th*order)*s;sn=np.sin(th*order)*sign*s
        den=1+rt*rt-2*cs*rt
        z=rng.standard_normal((N,B,m.n))
        sd=sc*np.sqrt((1-rt*rt)/den);x=z[0]*g*sd;forces=np.zeros((N,B,n));assert N%(8*stride)==0
        # log free seam density / proposal density, including the determinant
        logw=-.5*np.log(den).sum(1)+np.log(g).sum()-.5*(z[0]**2)@(g*g-1)
        Y=(x*cs+x[:,ix]*sn)
        z[0]=x
        for j in range(N-1):
            if shift and j%stride==0:force=score(x)
            forces[j]=force
            y=z[j+1]
            if shift:
                t=(N-j-1)*h
                u=-shift*force*(dev[j][:n]*np.tanh(m.w[:n]*t*1.7))
                logw-=((y[:,:n]+.5*u)*u).sum(1)
                y[:,:n]+=u
            y*=dev[j];y+=left[j]*x;y+=right[j]*Y
            x=y
        if stride==1:forces[-1]=score(x)
        else:forces[-1]=force
        logw=mixw(z,forces,cs,sn,ix,g,sd,left,right,dev,m.w,h,shift,-.5*np.log(den).sum(1),logw,8)
        del forces
        if 'corr' in prefix:
            v,jj=trace_correction(m,z,h)
            R=jj.sum(0)+1.e-11
            w0=np.exp(logw+T*(eref-v.mean(0)))
            # A sixth-power log allowance needs a global cap at very large
            # fields to preserve integrability. The bound below majorizes
            # the one from min V, and is >= 8 on every path. For all saved
            # data B*max(mean(R)) < 2.44, so no sampled value changes.
            c=hi(m.R,L)[0]+m.b.wick
            floorV=m.area*(-m.r*c/2+58*c*c/8-1.5*(m.r-29*c)**2/58)
            R=np.minimum(R,np.maximum(8.,T*(v.mean(0)-floorV)+1.e-11))
            w=w0*np.expm1(R)
            d=np.array([w,w0,w+w0,R])
        else:
            v=m.b.energy(z)
            d=np.array([np.exp(logw+T*(eref-v[k::p].mean(0))) for p,k in [(1,0),(2,0),(2,1)]])
            w=d[0];d=np.array([w,d[1:].mean(0),np.exp(np.minimum(0.,logw)),v.mean(0)])
        assert np.isfinite(d).all()
        data.append(np.r_[d.mean(1),w.max(),np.mean(w*w),w[::2].mean(),w[1::2].mean()])
        if (a+1)%4==0 or a+1==nb:
            save(fn,data=data,rng=json.dumps(rng.bit_generator.state),**metadata)
            z1=np.array(data)
            print(prefix,i,rep,len(z1)*B,round(time.perf_counter()-start,2),z1[:,:4].mean(0),z1[:,:3].std(0)/np.sqrt(len(z1)),z1[:,4].max(),z1[:,0].mean()**2/z1[:,5].mean(),flush=True)
if __name__=='__main__':
    i,L,N,T,B,nb,rep,prefix,st,sh,seed=sys.argv[1:]
    loop(int(i),int(L),int(N),float(T),int(B),int(nb),int(rep),prefix,int(st),float(sh),int(seed))
