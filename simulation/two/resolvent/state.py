from fit import *
from types import SimpleNamespace
from evaluate_plan import Plan
def save(name,source_name,margin=10.,R=18,full=16,cut=24):
 from vacuum import root
 z=np.load(out/f'{source_name}.npz'); theta=z['theta'];m=physical()
 y=np.load(root/'inputs/sphere300_cpeps.npz')
 s,Q,f,labels=form(m,R=R,full=full,cut=cut)
 np.savez_compressed(out/f'{name}.npz',theta=theta,offset=z['offset'],labels=json.dumps(labels),margin=margin,scale=.5,
    n=4,rank=R,rank_full=full,cut=cut,L=72,core=36,R=3.,mass=.235,g=58.,mu=.5,Lambda=4.,r=.32515080056693885,
    poles=y['poles'],residues=y['residues'],quadratic=Q[:73]@theta)
def uv(m,full,cut):
 t=rule(72,full);c=powers(t,72,4,1)[:,0]*58/48
 return [dict(kind='local',t=float(z),deg=4,power=0,L=wavenumber2(z,shell(m)[1],72,cut)) for z in t],np.r_[np.zeros(73),c]
class Part:
 def __init__(self,m,ss,b):
    self.m=m;self.s=ss;self.b=b;self.a=np.zeros_like(b)
    self.plan=Plan(self)
    self.rad=self.b[:73];self.terms=[]
    for (L,g,M,deg,c),(_,_,f,cut,loc,S) in self.plan.terms:
        H=np.minimum((np.arange(deg+1)-1)*L,cut+L);H[cut<0]=-1
        nm=max(M,max(H))
        k=np.zeros((deg+1,(nm+1)**2));k[:,:S.shape[1]]=S[:,:,1]
        hh=np.zeros_like(k);af=f*f*m.A[:len(f)];d=af.sum()/m.area
        for l in np.where(cut>=0)[0]:
            u=cut[l];v=H[l];g=max(g,((l-1)*L+v+2)//4)
            y,wt=roots_legendre((L+u+v)//2+1)
            P=legvander(y,max(L,u,v));w=(2*np.arange(P.shape[1])+1)/m.area
            j=P[:,:u+1]@(k[l,np.arange(u+1)**2]*w[:u+1]);t=P[:,:L+1]@(af[np.arange(L+1)**2]*w[:L+1])
            hh[l,:(v+1)**2]=repeat((wt*t*j*m.area/2)@P[:,:v+1])
        polar,wt=grid(m.R,g,nm)
        fields=polar,wt,f,np.array([cut,H],np.int32).T,loc[:,1],k,hh
        self.terms.append(((L,int(g),int(nm),deg,float(c),float(d)),[np.ascontiguousarray(a) for a in fields]))
 def eval(self,x):
    m=self.m;B=len(x);x=np.ascontiguousarray(x)

    q=np.add.reduceat(x*x,np.arange(m.L+1)**2,axis=1)
    q-=(2*np.arange(m.L+1)+1)*.5/m.a[np.arange(m.L+1)**2]
    data=np.zeros((B,2));grad=2*x*self.rad[m.l]
    data[:,0]=q@self.rad
    data[:,1]=np.dot(self.rad,(2*np.arange(m.L+1)+1)*m.A[np.arange(m.L+1)**2])
    for args,fields in self.terms:
        fuse.group(B,m.n,*args,*[v.ctypes.data for v in fields],x.ctypes.data,data.ctypes.data,grad.ctypes.data)
    drift=data[:,1]-np.einsum('ij,ij,j->i',x,grad,m.w)
    return data[:,0],drift,grad*np.sqrt(m.A)
 def U(self,x):return self.plan.parts(x)[1]

class Ground(Fast):
 def __init__(self,name,R=None,full=None,cut=None):
    self.name=name;self.m=m=physical()
    z=np.load(out/f'{name}.npz');self.offset=float(z['offset']);self.margin=float(z['margin']);self.scale=float(z['scale'])
    self.sigma=0.;self.mass=.235;self.delta=delta(m)
    self.theta=z['theta']
    R=R or int(z['rank']);full=full or int(z['rank_full']);cut=cut or int(z['cut'])
    s,Q,f,labels=form(m,R=R,full=full,cut=cut)
    self.Q=Q;self.s=s;self.b=Q@self.theta+f
    assert json.loads(str(z['labels']))==[list(t) for t in labels]
    assert np.max(abs(z['quadratic']-self.b[:73]))<1.e-9
    st,b=uv(m,full,cut)
    self.B=Part(m,st,b)
    # Difference between full variational action and the leading quartic.
    sub=[dict(u,L=min(u['L'],36)) for u in st]
    self.D=Part(m,sub+[u for k,u in enumerate(s) if f[73+k]==0],np.r_[self.b[:73],-b[73:],self.b[73:][f[73:]==0]])
 def U(self,x):
    x=np.ascontiguousarray(x)
    return self.B.U(x)+self.guard(self.D.U(x))[0]
 def eval(self,x):
    x=np.ascontiguousarray(x)
    a,da,za=self.B.eval(x);v,dv,zv=self.D.eval(x)
    f,p,d=self.guard(v);self.distance=v-self.offset+self.margin
    z=za+p[:,None]*zv
    e=da+p*dv+.5*d*np.einsum('ij,ij->i',zv,zv)-.5*np.einsum('ij,ij->i',z,z)
    return a+f,e,z
