import numpy as np, os,sys,json,time,hashlib
from bulk import Bulk
from pathlib import Path
root=Path(__file__).parent.resolve()
def save(path,**kw):
    f=str(path)+'.tmp.npz'
    np.savez(f,**kw)
    os.replace(f,path)
class Model:
    def __init__(self,id,L=None,source=None):
        self.id=id
        m=self.src=dict(np.load(root/f'inputs/s{id}.npz')) if source is None else source
        self.R=float(m['R'])
        self.r=float(m['physical_r'])
        if L is None:L=int(m['L'])
        self.L=L;self.b=Bulk(self.R,L,self.r);self.n=self.b.n
        self.l=np.floor(np.sqrt(np.arange(self.n))).astype(int)
        self.a=self.b.alpha0;self.w=self.b.omega;self.A=self.b.A
        self.area=self.b.area
        if source is None:assert np.isclose(self.r,float(m['mass']+58*m['dr']),rtol=1e-14)
    def draw(self,rng,n):
        return rng.standard_normal((n,self.n))/np.sqrt(2*self.a)
    def make(self,rank):
        if rank==0:times=[.12]
        elif rank==1:times=[.015,.09,.28,.75]
        else:times=[0,.027,.085,.17,.34,.64,1.2,2.3]
        return [dict(t=t,L=min(self.L,int(np.searchsorted(self.w[np.arange(self.L+1)**2],11/t+.5))) if t else self.L,kind='v4') for t in times]
    def feature(self,x,spec):
        L=spec['L'];N=(L+1)**2
        f=self.b.F[:N]*np.exp(-spec['t']*(self.w[:N]-.5))
        if spec.get('power'):f*= (self.w[:N]/.5)**spec['power']
        c=np.sum(.5*f*f/self.a[:N])/self.area
        d=np.sum(f*f*self.A[:N])/self.area
        if spec['kind']=='v4':
            bi=Bulk(self.R,L,0,24)
            scale=f/bi.F
            v,g=bi(x[:,:N]*scale)
            q=(x[:,:N]**2)@(f*f)
            diff=bi.wick-c
            v+=6*diff*(q-self.area*bi.wick)+3*diff**2*self.area
            g*=scale; g+=12*diff*x[:,:N]*(f*f)
            lap2=6*d*(q-self.area*c)
        else: return self.advanced(x,spec,f,c,d)
        return v,g,lap2
    def feats(self,x,specs,prec='f'):
        # value, negative oscillator excitation operator, gradients times sqrt(A).
        l=self.l;a=self.a;w=self.w
        q=np.add.reduceat(x*x,np.arange(self.L+1)**2,axis=1)
        q-= (2*np.arange(self.L+1)+1)*(.5/a[np.arange(self.L+1)**2])
        vs=[q];ds=[-2*w[np.arange(self.L+1)**2]*q];gs=[]
        for sp in specs:
            v,g,h=self.feature(x,sp)
            n=g.shape[1]
            vs.append(v[:,None]);ds.append((h-np.einsum('ij,ij,j->i',g,x[:,:n],w[:n]))[:,None])
            gs.append((g*np.sqrt(self.A[:n])).astype(prec,copy=False))
        return np.concatenate(vs,axis=1),np.concatenate(ds,axis=1),gs
    def calc(self,x,feats,b,jac=False):
        vs,ds,gs=feats
        p=self.L+1
        u=vs@b; v=ds@b; z=x*(2*np.sqrt(self.A)*b[:p][self.l])
        for a,g in zip(b[p:],gs):z[:,:g.shape[1]]+=float(a)*g
        g2=np.einsum('ij,ij->i',z,z)
        e=v-.5*g2
        if not jac:return u,e,z
        j=ds.copy()
        j[:,:p]-=2*np.add.reduceat(x*z*np.sqrt(self.A),np.arange(p)**2,axis=1)
        for k,g in enumerate(gs):j[:,p+k]-=np.einsum('ij,ij->i',z[:,:g.shape[1]],g)
        return u,e,j
    def evaluate(self,x,specs,b,grad=False):
        u,e,z=self.calc(x,self.feats(x,specs,'d'),b)
        e+=self.b.energy(x)
        if grad:return u,e,z/np.sqrt(self.A)
        return u,e
def fit(m,x,specs,b0=None,nit=10,reg=1.e-8,output=None,prior=None,disp=True,ratio=1.):
    f=m.feats(x,specs); V=m.b.energy(x)
    b=np.zeros(f[0].shape[1])
    if b0 is not None:b[:len(b0)]=b0
    for i in range(nit+1):
        u,e,j=m.calc(x,f,b,True)
        e+=V;p=ratio*np.exp(-2*(u-u.min()));p/=p.sum()
        e0=p@e;e-=e0
        var=p@e**2
        if disp:print('fit',m.id,i,round(e0,7),round(var,8),'ESS',round(1/(p@p)),round(u.min(),4),round(u.max(),4),flush=True)
        if output: save(output,b=b,specs=json.dumps(specs),L=m.L,id=m.id,it=i,E=e0,V=var)
        if i==nit:break
        j-=p@j
        H=(j.T*p)@j
        r=reg*np.maximum(1e-12,np.diag(H))
        tar=j.T@(p*e)
        step=np.linalg.solve(H+np.diag(r),-tar-b*r)
        b+=step*([.78,.93][i] if i<2 and b0 is None else 1.)
    return b
def validate(m,x,specs,b):
    u,e=m.evaluate(x,specs,b)
    w=np.exp(-2*u);w/=w.sum()
    e0=w@e;v=(e-e0)**2;v0=w@v
    return [e0,np.linalg.norm(w*(e-e0)),v0,np.linalg.norm(w*(v-v0)),1/(w@w),u.min(),u.max()]
if __name__=='__main__':
    id=int(sys.argv[1]);m=Model(id);rng=np.random.default_rng(89425+id)
    x=m.draw(rng,16384);y=m.draw(rng,24576)
    for rank in range(3):
        specs=m.make(rank)
        name=f'out/base{id}_{rank}.npz'
        b=fit(m,x,specs,output=name)
        print('rank',rank,'coeff',b,flush=True)
        print('VALID',rank,validate(m,y,specs,b),flush=True)
