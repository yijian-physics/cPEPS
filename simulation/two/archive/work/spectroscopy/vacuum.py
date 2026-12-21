import numpy as np,time,os,sys,hashlib,json
from extend import Extended,Bulk,root,grid,repeat,save,ct
from amplitude import Plan
class Vacuum:
 def __init__(self,i):
    fn=root/'inputs'/f'sphere{i}_cpeps.npz'
    self.digest=hashlib.sha256(fn.read_bytes()).hexdigest()
    z=np.load(fn); assert z['id']==i and z['Lambda']==4 and z['mu']==.5 and z['g']==58.
    self.m=m=Extended(i,int(z['L']),dict(R=z['R'],physical_r=z['r']))
    self.mass=float(z['mass']); self.a=z['guard_coeff'];self.b=z['local_nonlinear_coeff']
    self.s=json.loads(str(z['specs'])); self.sigma=float(z['sigma'])
    self.margin=float(z['margin']);self.offset=float(z.get('offset',0));self.scale=float(z['scale'])
    assert np.array_equal(m.a,z['alpha'])
    self.plan=Plan(self)
    # Change in coincident free covariance of the omitted field when its Gaussian
    # kernel is the actual eight-pole tail of the tensor.
    l=np.arange(m.L+1,4097);q=l*(l+1)/m.R**2;A=1+q/16
    alpha=np.sqrt((q+.25)/A);beta=4-np.sum(z['residues']/(q[:,None]+z['poles']),axis=1)
    self.delta=((2*l+1)/A**2)@(.5/beta-.5/alpha)/m.area
 def guard(self,d):
    u=np.minimum(d-self.offset+self.margin,0)/self.scale;p=1/np.hypot(1,u)
    return d-self.offset+self.scale*u*(p-1),p**3,-(3/self.scale)*u*p**5
 def U(self,x):
    a,b=self.plan.parts(x)
    return a+self.guard(b)[0]
class Proposal:
 def __init__(self,v,L=None):
    m=v.m;self.m=m
    a=np.load(root/'inputs'/f'base{m.id}_1.npz')['b']
    L=round(5*m.R) if L is None else L
    self.n=(L+1)**2
    self.q=2*a[m.l[:self.n]]
    self.terms=[]
    for t,l,u in zip([.015,.09,.28,.75],[L,L,round(3*m.R),round(2.3*m.R)],a[-4:]):
        l=min(l,L);n=(l+1)**2
        op=Bulk(m.R,l,0,24);f=np.exp(-t*(m.w[:n]-.5))
        c=np.sum(.5*(f*op.F)**2/m.a[:n])/m.area
        self.q[:n]+=12*u*(op.wick-c)*(op.F*f)**2
        self.terms.append((op,n,f,f*u))
 def grad(self,x):
    g=x*self.q
    for op,n,f,u in self.terms:g[:,:n]+=op(x[:,:n]*f)[1]*u
    return g
 def draw(self,rng,B,steps=12,dur=2.7,g0=1.4,g1=1.13):
    m=self.m;n=self.n
    a=np.sqrt(2*m.a[:n])
    g=np.ones(n);g[:4]=[g0,g1,g1,g1]
    X=m.draw(rng,B)
    z=X[:,:n]*a;p=rng.normal(size=z.shape)
    ll=np.sum(np.log(g))+.5*(z*z+p*p).sum(1)
    z*=g
    # Anneal from the inflated Gaussian to the nonlinear four-filter guide.
    # Each kick and rotation preserves the joint dX dp volume.
    h=dur/steps;c=np.cos(h);s=np.sin(h)
    for j in range(steps+1):
        t=j/steps
        if j==0:F=(g**-2-1)*z
        else:F=(1-t)*(g**-2-1)*z+2*t*self.grad(z/a)/a
        p-=F*(h if 0<j<steps else .5*h)
        if j<steps:z,p=c*z+s*p,c*p-s*z
    X[:,:n]=z/a
    ll-=.5*(z*z+p*p).sum(1)
    return X,ll
if __name__=='__main__':
 for i in [300,250,200,150]:
    v=Vacuum(i);p=Proposal(v);rng=np.random.default_rng(i+30000)
    for args in [(12,2.7),(22,5.),(12,2.7,1.65,1.16)]:
        t=time.time();x,l=p.draw(rng,384,*args);t1=time.time();d=v.U(x)
        w=np.exp(l-2*d);w/=w.mean()
        print(i,args,'time ms',np.round(np.diff([t,t1,time.time()])*1000/384,3),'ESS',round(1/np.mean(w*w),3),'max',round(max(w),2),'x0',np.round([x[:,0].std(),np.mean(x[:,0]**2*w)**.5],3),'delta',v.delta,flush=True)
