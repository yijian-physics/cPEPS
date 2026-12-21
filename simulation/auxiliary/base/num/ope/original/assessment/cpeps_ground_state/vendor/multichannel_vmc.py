"""Resource enlargement: several compensated local quartic auxiliary fields.

The joint Gaussian plus-sector is correlated across all fields. No separate
momentum restriction is imposed. The physical Hamiltonian is unchanged.
"""
import numpy as np,time
from scipy.optimize import minimize
from sphere_vmc import SphereCPEPS,Physical

class MultiSphereCPEPS(SphereCPEPS):
    def __init__(self,p=Physical(),L=4,beta=4.,poles=(4.,16.),D=8,tail=2048):
        super().__init__(p,L,beta,s=poles[0],D=D,tail=tail)
        self.aux_poles=np.array(poles);self.channels=len(poles)
        self.Jmulti=1/(1+self.q[None,:]/self.aux_poles[:,None])
        self.Cauxmulti=(np.sum(self.Jmulti,axis=1)+beta**2*np.sum(self.Jmulti**2/(2*self.a_ref),axis=1))/self.area

    def samples(self,power,seed):
        from scipy.special import ndtri
        from scipy.stats import qmc
        return ndtri(qmc.Sobol(2*self.channels*self.n,scramble=True,seed=seed).random_base2(power)).reshape(-1,2,self.channels,self.n)

    def gaussian(self,zalpha):
        a=super().gaussian(zalpha)
        P=self.beta**2*np.sum(self.Jmulti,axis=0);B=a['alpha']+P
        a['P']=P;a['B']=B
        a['cs']=a['dc']-np.sum(self.F**2*P/(2*a['alpha']*B))/self.area
        J=self.Jmulti.T
        ct=self.beta**2*J[:,:,None]*J[:,None,:]/a['alpha'][:,None,None]
        ct+=np.eye(self.channels)[None,:,:]*J[:,:,None]
        a['chol']=np.linalg.cholesky(ct)
        return a

    def arrays(self,z,theta,observables=False):
        a=self.gaussian(theta[0]);lams=np.exp(theta[1:]);us=lams/self.beta**4
        t=np.einsum('nij,bjn->bin',a['chol'],z[:,0]);d=z[:,1]*np.sqrt(self.Jmulti)
        x=(t+d)/np.sqrt(2);xp=(t-d)/np.sqrt(2)
        S=np.zeros(len(z));h=np.zeros((len(z),self.n));hp=h.copy()
        for c in range(self.channels):
            f=x[:,c]@self.Y;fp=xp[:,c]@self.Y;f2=f*f;fp2=fp*fp;C=self.Cauxmulti[c];u=us[c]
            S+=u/24*((f2*f2+fp2*fp2-6*C*(f2+fp2))@self.w)
            du=u/6*((f*f2-3*C*f)*self.w)@self.Y.T
            dup=u/6*((fp*fp2-3*C*fp)*self.w)@self.Y.T
            h+=du*(self.beta*self.Jmulti[c]);hp+=dup*(self.beta*self.Jmulti[c])
        m=self.beta*np.sum(t,axis=1)/(np.sqrt(2)*a['B']);v=(m*self.F)@self.Y
        v2=v*v;v2int=v2@self.w;v4int=(v2*v2)@self.w
        normal2=v2int+self.area*a['cs']
        normal4=v4int+6*a['cs']*v2int+3*a['cs']**2*self.area
        free=a['eg']+.5*np.sum(a['D']*(m*m-a['P']/(2*a['alpha']*a['B'])),axis=1)
        ebase=free+self.p.r/2*normal2+self.p.g/24*normal4
        e=ebase+.5*np.sum(self.A*h*hp,axis=1)
        known=a['eg']+self.area*(self.p.r*a['dc']/2+self.p.g*a['dc']**2/8)
        out=dict(S=S,e=e,ebase=ebase,known_energy=known,a=a)
        if observables:
            var0=1/(2*a['B'][0]);m0=m[:,0]
            out.update(m2=m0*m0+var0,m4=m0**4+6*var0*m0*m0+3*var0**2,
                       normal2=normal2,normal4=normal4,v=v,m=m,
                       known_m2=1/(2*a['alpha'][0]),known_m4=3/(4*a['alpha'][0]**2))
        return out

    def evaluate(self,z,theta,details=False,batch=1024):
        out=super().evaluate(z,theta,details,batch)
        if details:
            out.update(channels=self.channels,auxiliary_poles=self.aux_poles.tolist(),lambdas=np.exp(theta[1:]).tolist(),
                       auxiliary_wick_constants=self.Cauxmulti.tolist())
            for key in ['s','lam','u','Caux']:out.pop(key,None)
        return out

    def optimize(self,power=12,seed=71,start=None,maxiter=130):
        z=self.samples(power,seed)
        if start is None:start=[self.zref]+[np.log(max(self.p.g/(2*self.channels),1e-3))]*self.channels
        hist=[];tick=time.perf_counter()
        def obj(th):
            if not self.zref-7<th[0]<self.zref+7 or np.any(np.array(th[1:]) < -14) or np.any(np.array(th[1:])>8):return 1e6+np.sum(np.array(th)**2)
            val=self.evaluate(z,th);hist.append([*map(float,th),val]);return val
        opt=minimize(obj,start,method='Nelder-Mead',options={'maxiter':maxiter,'xatol':.002,'fatol':1e-7,'adaptive':True})
        out=self.evaluate(z,opt.x,True);out.update(optimizer_success=bool(opt.success),iterations=int(opt.nit),evaluations=int(opt.nfev),
                    optimization_seconds=time.perf_counter()-tick,optimization_seed=seed,optimization_power=power,history=hist)
        return out
