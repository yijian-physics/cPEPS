"""Finite-coupling sphere cPEPS with analytic Gaussian compensation.

The action is local and SO(3) invariant. All m at each l are kept.
The contraction uses whole-sphere QMC, NOT boundary-cMPS compression.
The saved D=8 Stieltjes Gaussian has a variational common pole shift.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,time,resource,argparse
from dataclasses import dataclass,asdict
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre,lpmv,gammaln,ndtri,eval_legendre,logsumexp
from scipy.stats import qmc
from scipy.optimize import brentq,minimize
from gaussian_reference import auxiliary_fields,target_alpha,target_defect

def harmonics(L,R=1.,quad_L=None):
    Q=L if quad_L is None else quad_L
    x,w=roots_legendre(2*Q+1); ph=2*np.pi*np.arange(4*Q+1)/(4*Q+1)
    xx,pp=np.meshgrid(x,ph,indexing='ij')
    weights=np.repeat(w,len(ph))*2*np.pi/len(ph)*R*R
    Y=[];ell=[]
    for l in range(L+1):
        for m in range(l+1):
            norm=np.exp(.5*(np.log((2*l+1)/(4*np.pi))+gammaln(l-m+1)-gammaln(l+m+1)))/R
            base=norm*lpmv(m,l,xx.ravel())
            if m==0:Y.append(base);ell.append(l)
            else:
                Y.extend([np.sqrt(2)*base*np.cos(m*pp.ravel()),np.sqrt(2)*base*np.sin(m*pp.ravel())]);ell.extend([l,l])
    return np.array(Y),np.array(ell),weights

@dataclass(frozen=True)
class Physical:
    R:float=1.
    Lam:float=4.
    mu:float=.5
    g:float=20.
    r:float=0.

class SphereCPEPS:
    def __init__(self,p=Physical(),L=4,beta=4.,s=None,D=8,tail=2048):
        self.p=p;self.L=L;self.beta=float(beta);self.s=p.Lam**2 if s is None else float(s)
        self.Y,self.ell,self.w=harmonics(L,p.R)
        self.n=len(self.ell);self.area=4*np.pi*p.R*p.R
        self.q=self.ell*(self.ell+1)/p.R**2
        self.A=1+self.q/p.Lam**2;self.F=1/self.A
        self.a_ref=target_alpha(self.q,p.Lam,p.mu)
        self.J=1/(1+self.q/self.s)
        self.poles,self.residues=auxiliary_fields(D,p.Lam,p.mu,'logarithmic')
        self.shift_min=brentq(lambda d:p.Lam-np.sum(self.residues/(self.poles+d)),-min(self.poles)+1e-10,0.)
        self.zref=np.log(-self.shift_min)
        self.lt=np.arange(tail+1,dtype=int);self.deg=2*self.lt+1
        self.qt=self.lt*(self.lt+1)/p.R**2;self.At=1+self.qt/p.Lam**2;self.Ft=1/self.At
        self.art=target_alpha(self.qt,p.Lam,p.mu)
        self.ctail=p.Lam**3*p.R**2/(8*np.pi*(tail+1)**2)
        self.Cref=float(np.sum(self.deg*self.Ft**2/(2*self.art))/self.area+self.ctail)
        self.Caux=float((np.sum(self.J)+beta**2*np.sum(self.J**2/(2*self.a_ref)))/self.area)
        self.orthogonality=float(np.max(np.abs((self.Y*self.w)@self.Y.T-np.eye(self.n))))

    def gaussian(self,zalpha):
        shift=self.shift_min+np.exp(zalpha)
        alpha=self.p.Lam-np.sum(self.residues/(self.q[:,None]+self.poles+shift),axis=-1)
        delta=target_defect(self.qt,self.p.Lam,self.p.mu)-np.sum(self.residues/(self.qt[:,None]+self.poles+shift),axis=-1)
        at=self.art+delta
        if np.any(at<=0):raise ValueError('nonpositive Gaussian kernel')
        eg=float(np.sum(self.deg*self.At*delta**2/(4*at)))
        dc=float(np.sum(self.deg*self.Ft**2*(-delta)/(2*at*self.art))/self.area)
        P=self.beta**2*self.J;B=alpha+P
        D=self.A*(self.a_ref**2-alpha**2)
        cs=dc-np.sum(self.F**2*P/(2*alpha*B))/self.area
        return dict(alpha=alpha,at=at,shift=shift,eg=eg,dc=dc,B=B,P=P,D=D,cs=cs,
                    st=np.sqrt(self.J+self.beta**2*self.J**2/alpha),sd=np.sqrt(self.J))

    def samples(self,power,seed):
        return ndtri(qmc.Sobol(2*self.n,scramble=True,seed=seed).random_base2(power)).reshape(-1,2,self.n)

    def arrays(self,z,theta,observables=False):
        za,loglam=theta;lam=np.exp(loglam);u=lam/self.beta**4
        a=self.gaussian(za);t=z[:,0]*a['st'];d=z[:,1]*a['sd']
        x=(t+d)/np.sqrt(2);xp=(t-d)/np.sqrt(2)
        f=x@self.Y;fp=xp@self.Y;f2=f*f;fp2=fp*fp
        S=u/24*((f2*f2+fp2*fp2-6*self.Caux*(f2+fp2))@self.w)
        du=u/6*((f*f2-3*self.Caux*f)*self.w)@self.Y.T
        dup=u/6*((fp*fp2-3*self.Caux*fp)*self.w)@self.Y.T
        h=du*(self.beta*self.J);hp=dup*(self.beta*self.J)
        m=self.beta*t/(np.sqrt(2)*a['B']);v=(m*self.F)@self.Y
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
        parts=[]
        for k in range(0,len(z),batch):
            part=self.arrays(z[k:k+batch],theta,details)
            part.pop('v',None) # not used here; held-out evaluator streams it separately
            parts.append(part)
        S=np.concatenate([a['S'] for a in parts]);prob=np.exp(-S-logsumexp(-S))
        e=np.concatenate([a['e'] for a in parts]);eb=np.concatenate([a['ebase'] for a in parts])
        def controlled(f,b,known):
            raw=float(prob@f);center=b-b.mean();var=float(center@center)
            # Unit controls become disastrous as a Gaussian zero mode softens:
            # their unweighted quartic tail fluctuates while the interacting
            # measure suppresses that tail. Use the ratio-estimator influence
            # function to select a bounded, variance-reducing coefficient.
            coeff=float(np.clip(((len(z)*prob*(f-raw))@center)/var,0.,1.)) if var>1e-30 else 0.
            return raw-coeff*(float(b.mean())-known),coeff
        energy,cv=controlled(e,eb,parts[0]['known_energy'])
        ess=float(1/(prob@prob))
        if not details:return energy
        a=parts[0]['a'];m2=np.concatenate([p['m2'] for p in parts]);m4=np.concatenate([p['m4'] for p in parts])
        m2v,cv2=controlled(m2,m2,parts[0]['known_m2'])
        m4v,cv4=controlled(m4,m4,parts[0]['known_m4'])
        n2=np.concatenate([p['normal2'] for p in parts]);n4=np.concatenate([p['normal4'] for p in parts])
        out=dict(physical=asdict(self.p),L=self.L,beta=self.beta,s=self.s,theta=list(map(float,theta)),
                 shift=float(a['shift']),alpha0=float(a['alpha'][0]),lam=float(np.exp(theta[1])),u=float(np.exp(theta[1])/self.beta**4),
                 energy=energy,raw_energy=float(prob@e),gaussian_control_energy=float(eb.mean()),
                 energy_control_coefficient=cv,moment_control_coefficients=[cv2,cv4],
                 gaussian_energy=float(parts[0]['known_energy']),ess=ess,ess_fraction=ess/len(z),samples=len(z),
                 phi00_second=m2v,phi00_fourth=m4v,binder=1-m4v/(3*m2v*m2v),
                 normal2=controlled(n2,n2,self.area*a['dc'])[0],
                 normal4=controlled(n4,n4,3*self.area*a['dc']**2)[0],
                 Cref=self.Cref,Caux=self.Caux,orthogonality_error=self.orthogonality,
                 uv_residue_sum=float(self.residues.sum()))
        power=np.zeros(self.L+1)
        m=np.concatenate([p['m'] for p in parts])
        for l in range(self.L+1):
            mask=self.ell==l
            sample_power=np.sum(m[:,mask]**2,axis=1)
            cond=(2*l+1)/(2*a['B'][mask][0])
            power[l]=controlled(sample_power,sample_power,(2*l+1)/(2*a['alpha'][mask][0])-cond)[0]+cond
        out['physical_power']=power.tolist()
        angles=np.array([np.pi/3,np.pi/2,2*np.pi/3,np.pi]);cg=[]
        for angle in angles:
            leg=eval_legendre(self.lt,np.cos(angle))
            val=np.sum(self.deg*self.Ft**2/(2*a['at'])*leg)
            for l in range(self.L+1):
                idx=l*l
                val+=self.F[idx]**2*(power[l]-(2*l+1)/(2*a['alpha'][idx]))*leg[l]
            cg.append(float(val/self.area))
        out['angles']=angles.tolist();out['phi_correlators']=cg
        out['phi_correlator_ratios']=(np.array(cg)/cg[-1]).tolist()
        return out

    def optimize(self,power=12,seed=71,start=None,maxiter=100):
        z=self.samples(power,seed)
        if start is None:start=[self.zref,np.log(max(self.p.g/2,1e-3))]
        hist=[];tick=time.perf_counter()
        def obj(th):
            if not self.zref-7<th[0]<self.zref+7 or not -14<th[1]<8:return 1e6+np.sum(np.array(th)**2)
            val=self.evaluate(z,th);hist.append([*map(float,th),val]);return val
        opt=minimize(obj,start,method='Nelder-Mead',options={'maxiter':maxiter,'xatol':.002,'fatol':1e-7,'adaptive':True})
        out=self.evaluate(z,opt.x,True);out.update(optimizer_success=bool(opt.success),iterations=int(opt.nit),evaluations=int(opt.nfev),
                    optimization_seconds=time.perf_counter()-tick,optimization_seed=seed,optimization_power=power,history=hist)
        return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--L',type=int,default=3);ap.add_argument('--R',type=float,default=1.)
    ap.add_argument('--g',type=float,default=20.);ap.add_argument('--r',type=float,default=0.);ap.add_argument('--beta',type=float,default=4.)
    ap.add_argument('--power',type=int,default=12);ap.add_argument('--seed',type=int,default=71);ap.add_argument('--output',default='results/pilot.json')
    args=ap.parse_args();p=Physical(R=args.R,g=args.g,r=args.r);o=SphereCPEPS(p,L=args.L,beta=args.beta)
    start=time.perf_counter();res=o.optimize(args.power,args.seed)
    res['validation']=[dict(seed=s,**o.evaluate(o.samples(args.power+2,s),res['theta'],True)) for s in [181,391]]
    res['wall_seconds']=time.perf_counter()-start;res['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    Path(args.output).parent.mkdir(parents=True,exist_ok=True);Path(args.output).write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps({k:v for k,v in res.items() if k not in ['history','validation']},indent=2))
    for v in res['validation']:print('validation',v['seed'],v['energy'],v['binder'],v['ess_fraction'])

if __name__=='__main__':main()
