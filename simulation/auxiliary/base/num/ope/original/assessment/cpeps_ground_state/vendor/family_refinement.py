"""Energy-only variational-family repair at a fixed near-crossing Hamiltonian.

Adds a second exactly UV-preserving Gaussian shape parameter. No Ising data
or correlator target enters any optimization or candidate selection.
"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
import argparse
import json
from pathlib import Path
import resource
import time
import numpy as np
from scipy.optimize import brentq, minimize

from sphere_vmc import SphereCPEPS, Physical
from multichannel_vmc import MultiSphereCPEPS
from gaussian_reference import target_defect

ROOT=Path(__file__).resolve().parent


class ShapeSphereCPEPS(SphereCPEPS):
    """Positive fixed residues; p'_a=rho*p_a+delta, alpha(0)=exp(theta0)."""
    def freeze_parameters(self,theta):
        """Initialize shape before external code calls gaussian(theta[0]).

        Theta is [log(alpha_zero), log(rho), log(lambda)], not the base
        class's [shift_coordinate, log(lambda)]. The Hamiltonian is unchanged.
        """
        self._logrho=float(theta[1])
        self.frozen_theta=np.asarray(theta,dtype=float).copy()
        return self

    def gaussian(self, log_alpha_zero):
        logrho=self._logrho
        key=(float(log_alpha_zero),float(logrho))
        if getattr(self,"_cached_key",None)==key:
            return self._cached_gaussian
        alpha_zero=float(np.exp(log_alpha_zero))
        rho=float(np.exp(logrho))
        if not 0<alpha_zero<self.p.Lam:
            raise ValueError("target alpha(0) must lie between zero and Lambda")
        centered=rho*(self.poles-self.poles.min())
        defect=self.p.Lam-alpha_zero
        tau=brentq(lambda t:np.sum(self.residues/(centered+t))-defect,
                   1e-13,float(np.sum(self.residues)/defect),xtol=1e-13)
        transformed=centered+tau
        shift=float(tau-rho*self.poles.min())
        alpha=self.p.Lam-np.sum(self.residues/(self.q[:,None]+transformed),axis=1)
        delta=target_defect(self.qt,self.p.Lam,self.p.mu)-np.sum(
            self.residues/(self.qt[:,None]+transformed),axis=1)
        at=self.art+delta
        if np.any(at<=0):
            raise ValueError("nonpositive Gaussian kernel")
        eg=float(np.sum(self.deg*self.At*delta**2/(4*at)))
        dc=float(np.sum(self.deg*self.Ft**2*(-delta)/(2*at*self.art))/self.area)
        P=self.beta**2*self.J
        B=alpha+P
        D=self.A*(self.a_ref**2-alpha**2)
        cs=dc-np.sum(self.F**2*P/(2*alpha*B))/self.area
        out=dict(alpha=alpha,at=at,shift=shift,eg=eg,dc=dc,B=B,P=P,D=D,cs=cs,
                 st=np.sqrt(self.J+self.beta**2*self.J**2/alpha),sd=np.sqrt(self.J),
                 rho=rho,transformed_poles=transformed,target_alpha_zero=alpha_zero)
        self._cached_key=key
        self._cached_gaussian=out
        return out

    def arrays(self,z,theta,observables=False):
        self._logrho=float(theta[1])
        return super().arrays(z,[theta[0],theta[2]],observables)

    def evaluate(self,z,theta,details=False,batch=1024):
        out=super().evaluate(z,theta,details,batch)
        if details:
            a=self._cached_gaussian
            out.update(family="two_Gaussian_shape_parameters",rho=float(np.exp(theta[1])),
                       target_alpha0=float(np.exp(theta[0])),lam=float(np.exp(theta[2])),
                       u=float(np.exp(theta[2])/self.beta**4),
                       transformed_poles=a["transformed_poles"].tolist(),
                       alpha_by_l=[float(a["alpha"][l*l]) for l in range(self.L+1)])
        return out

    def optimize(self,power=14,seed=71,start=None,maxiter=150):
        z=self.samples(power,seed)
        if start is None:
            start=[np.log(self.p.mu),0.,np.log(max(self.p.g/2,1e-3))]
        hist=[]
        tick=time.perf_counter()
        def objective(theta):
            if not -7<theta[0]<np.log(self.p.Lam)-0.002 or not -3<theta[1]<3 or not -14<theta[2]<8:
                return 1e6+float(np.sum(np.asarray(theta)**2))
            try:
                value=self.evaluate(z,theta)
            except (ValueError,FloatingPointError):
                return 1e6
            hist.append([*map(float,theta),value])
            return value
        opt=minimize(objective,start,method="Nelder-Mead",options={
            "maxiter":maxiter,"xatol":0.002,"fatol":1e-7,"adaptive":True,
            "initial_simplex":np.array([start,np.array(start)+[.08,0,0],
                                       np.array(start)+[0,.10,0],np.array(start)+[0,0,.10]])})
        out=self.evaluate(z,opt.x,True)
        out.update(optimizer_success=bool(opt.success),iterations=int(opt.nit),
                   evaluations=int(opt.nfev),optimization_seconds=time.perf_counter()-tick,
                   optimization_seed=seed,optimization_power=power,history=hist)
        return out


class ShapeMultiSphereCPEPS(MultiSphereCPEPS):
    """The same Gaussian relaxation in the genuinely joint multifield norm."""
    freeze_parameters=ShapeSphereCPEPS.freeze_parameters

    def gaussian(self,log_alpha_zero):
        a=ShapeSphereCPEPS.gaussian(self,log_alpha_zero).copy()
        P=self.beta**2*np.sum(self.Jmulti,axis=0)
        B=a['alpha']+P
        a['P']=P
        a['B']=B
        a['cs']=a['dc']-np.sum(self.F**2*P/(2*a['alpha']*B))/self.area
        J=self.Jmulti.T
        covariance=self.beta**2*J[:,:,None]*J[:,None,:]/a['alpha'][:,None,None]
        covariance+=np.eye(self.channels)[None,:,:]*J[:,:,None]
        a['chol']=np.linalg.cholesky(covariance)
        return a

    def arrays(self,z,theta,observables=False):
        self._logrho=float(theta[1])
        return MultiSphereCPEPS.arrays(self,z,[theta[0],*theta[2:]],observables)

    def evaluate(self,z,theta,details=False,batch=1024):
        out=SphereCPEPS.evaluate(self,z,theta,details,batch)
        if details:
            out.update(family='two_Gaussian_shape_parameters_multichannel',
                       channels=self.channels,auxiliary_poles=self.aux_poles.tolist(),
                       lambdas=np.exp(theta[2:]).tolist(),rho=float(np.exp(theta[1])),
                       auxiliary_wick_constants=self.Cauxmulti.tolist(),
                       transformed_poles=self._cached_gaussian['transformed_poles'].tolist())
            for key in ['s','lam','u','Caux']:out.pop(key,None)
        return out

    def optimize(self,power=14,seed=71,start=None,maxiter=180):
        z=self.samples(power,seed)
        if start is None:
            start=[np.log(self.p.mu),0.]+[np.log(self.p.g/(2*self.channels))]*self.channels
        tick=time.perf_counter()
        hist=[]
        def objective(theta):
            if not -7<theta[0]<np.log(self.p.Lam)-.002 or not -3<theta[1]<3 or np.any(theta[2:]<-14) or np.any(theta[2:]>8):
                return 1e6+float(np.sum(theta**2))
            value=self.evaluate(z,theta)
            hist.append([*map(float,theta),value])
            return value
        initial=np.array([start,*[np.array(start)+np.eye(len(start))[i]*.10 for i in range(len(start))]])
        opt=minimize(objective,start,method='Nelder-Mead',options={
            'maxiter':maxiter,'xatol':.002,'fatol':1e-7,'adaptive':True,'initial_simplex':initial})
        out=self.evaluate(z,opt.x,True)
        out.update(optimizer_success=bool(opt.success),iterations=int(opt.nit),evaluations=int(opt.nfev),
                   optimization_seconds=time.perf_counter()-tick,optimization_seed=seed,
                   optimization_power=power,history=hist)
        return out


def physical_at(R,L,rbar=-.35,*,Lam=4.,mu=.5,g=20.):
    """Convert a common polynomial mass using the actual fixed H0 and coupling."""
    initial=Physical(R=R,Lam=Lam,mu=mu,g=g,r=0.)
    probe=SphereCPEPS(initial,L=L,beta=4.,s=4.)
    Cflat=initial.Lam**2/(4*np.pi*(initial.Lam+initial.mu))
    return Physical(R=R,Lam=Lam,mu=mu,g=g,r=rbar+g/2*(probe.Cref-Cflat))


def validation(model,theta,power=16,seeds=(1123,2141)):
    rows=[]
    for seed in seeds:
        row=model.evaluate(model.samples(power,seed),theta,True)
        row["seed"]=seed
        rows.append(row)
    energies=np.array([v["energy"] for v in rows])
    return dict(rows=rows,energy_mean=float(energies.mean()),
                energy_replica_sd=float(energies.std(ddof=1)) if len(rows)>1 else None,
                energy_mean_se=float(energies.std(ddof=1)/np.sqrt(len(rows))) if len(rows)>1 else None,
                binder_mean=float(np.mean([v["binder"] for v in rows])),
                odd_ratio_mean=np.mean([v["phi_correlator_ratios"] for v in rows],axis=0).tolist(),
                min_ess_fraction=float(min(v["ess_fraction"] for v in rows)))


def compact_report(record):
    opt=record["optimization"]
    val=record["validation"]
    return {"label":record["label"],"R":opt["physical"]["R"],"L":opt["L"],
            "beta":opt["beta"],"s":opt.get("s",opt.get("auxiliary_poles")),"alpha0":opt["alpha0"],
            "rho":opt.get("rho",1.),"lambda":opt.get("lam",opt.get("lambdas")),
            "energy_mean":val["energy_mean"],"energy_mean_se":val["energy_mean_se"],
            "binder_mean":val["binder_mean"],"min_ess_fraction":val["min_ess_fraction"],
            "optimization_seconds":opt["optimization_seconds"]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["all","profile","candidates","shape","radius","confirm","joint"],default="all")
    parser.add_argument("--output",default=str(ROOT/"family_refinement_results.json"))
    args=parser.parse_args()
    path=Path(args.output)
    result=json.loads(path.read_text()) if path.exists() else {
        "purpose":"Energy-only family enlargement at fixed rbar=-0.35; no correlator target fitted",
        "physical":{"Lambda":4.,"mu":.5,"g":20.,"rbar":-.35},
        "validation_seeds":[1123,2141],"records":[]}
    start=time.perf_counter()
    def save():
        result["last_run_wall_seconds"]=time.perf_counter()-start
        result["peak_RSS_MiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        path.write_text(json.dumps(result,indent=2)+"\n")
    def add(label,model,opt,val):
        record=dict(label=label,optimization=opt,validation=val)
        result["records"]=[r for r in result["records"] if r["label"]!=label]+[record]
        save()
        print(json.dumps(compact_report(record)),flush=True)

    p=physical_at(1.,4)
    if args.stage in ["all","profile"]:
        model=SphereCPEPS(p,L=4,beta=4.,s=4.)
        z=model.samples(13,901)
        t=time.perf_counter()
        for _ in range(3):model.evaluate(z,[model.zref,np.log(8.)])
        result["profile"]={"L":4,"samples":len(z),"mean_evaluation_seconds":(time.perf_counter()-t)/3}
        save()
        print(json.dumps({"profile":result["profile"]}),flush=True)
    if args.stage in ["all","candidates"]:
        # Six bounded candidates, rather than an exhaustive 3-by-4 grid.
        for beta,s in [(4.,4.),(2.,4.),(8.,4.),(4.,2.),(4.,8.),(4.,16.)]:
            model=SphereCPEPS(p,L=4,beta=beta,s=s)
            opt=model.optimize(power=13,seed=71,maxiter=110)
            val=validation(model,opt["theta"])
            add(f"base_R1_beta{beta:g}_s{s:g}",model,opt,val)
    if args.stage in ["all","shape"]:
        bases=[r for r in result["records"] if r["label"].startswith("base_R1_")]
        # Choose the non-Gaussian channel by independently estimated energy only.
        best=min(bases,key=lambda r:r["validation"]["energy_mean"])
        chosen=[next(r for r in bases if r["label"]=="base_R1_beta4_s4")]
        if best["label"]!=chosen[0]["label"]:chosen.append(best)
        for base in chosen:
            old=base["optimization"]
            model=ShapeSphereCPEPS(p,L=4,beta=old["beta"],s=old["s"])
            theta=[np.log(old["alpha0"]),0.,np.log(old["lam"])]
            opt=model.optimize(power=14,seed=71,start=theta,maxiter=180)
            val=validation(model,opt["theta"])
            add(f"shape_R1_beta{old['beta']:g}_s{old['s']:g}",model,opt,val)
    if args.stage in ["all","radius"]:
        p2=physical_at(1.5,6)
        model=SphereCPEPS(p2,L=6,beta=4.,s=4.)
        opt=model.optimize(power=13,seed=71,maxiter=110)
        val=validation(model,opt["theta"])
        add("base_R1.5_beta4_s4",model,opt,val)
        flexible=ShapeSphereCPEPS(p2,L=6,beta=4.,s=4.)
        start2=[np.log(opt["alpha0"]),0.,np.log(opt["lam"])]
        opt2=flexible.optimize(power=14,seed=71,start=start2,maxiter=180)
        val2=validation(flexible,opt2["theta"])
        add("shape_R1.5_beta4_s4",flexible,opt2,val2)
    if args.stage=="confirm":
        paired=[]
        for R,L in [(1.,4),(1.5,6)]:
            base_label=f"base_R{R:g}_beta4_s4"
            shape_label=f"shape_R{R:g}_beta4_s4"
            base_old=next(r for r in result["records"] if r["label"]==base_label)
            shape_old=next(r for r in result["records"] if r["label"]==shape_label)
            phys=physical_at(R,L)
            model=SphereCPEPS(phys,L=L,beta=4.,s=4.)
            base=model.optimize(power=14,seed=71,start=base_old["optimization"]["theta"],maxiter=110)
            flexible=ShapeSphereCPEPS(phys,L=L,beta=4.,s=4.)
            different_start=shape_old["optimization"]["theta"].copy()
            different_start[1]=np.log(.7)
            shape=flexible.optimize(power=14,seed=71,start=different_start,maxiter=180)
            old_opt=shape_old["optimization"]
            if old_opt["energy"]<shape["energy"]:
                shape=old_opt.copy()
                shape["alternate_start_initial_energy"]=float(flexible.evaluate(
                    flexible.samples(14,71),different_start))
            seeds=(1123,2141,4153)
            base_val=validation(model,base["theta"],17,seeds)
            shape_val=validation(flexible,shape["theta"],17,seeds)
            add(f"confirmed_base_R{R:g}",model,base,base_val)
            add(f"confirmed_shape_R{R:g}",flexible,shape,shape_val)
            differences=np.array([s["energy"]-b["energy"] for s,b in zip(shape_val["rows"],base_val["rows"])])
            pair=dict(R=R,L=L,shape_minus_base_energy=float(differences.mean()),
                      paired_energy_difference_se=float(differences.std(ddof=1)/np.sqrt(len(differences))),
                      paired_energy_differences=differences.tolist(),
                      shape_minus_base_binder=shape_val["binder_mean"]-base_val["binder_mean"],
                      base_odd_ratios=base_val["odd_ratio_mean"],
                      shape_odd_ratios=shape_val["odd_ratio_mean"],
                      base_alpha0=base["alpha0"],shape_alpha0=shape["alpha0"],rho=shape["rho"],
                      optimizer_power=14,validation_power=17,validation_seeds=list(seeds))
            paired.append(pair)
            result["paired_confirmations"]=paired
            save()
            print(json.dumps({"paired_confirmation":pair}),flush=True)
    if args.stage=='joint':
        model=MultiSphereCPEPS(p,L=4,beta=4.,poles=(4.,16.))
        old_path=ROOT/'results'/'multichannel_R1_initial.json'
        start_joint=json.loads(old_path.read_text())['theta'] if old_path.exists() else None
        base=model.optimize(power=14,seed=71,start=start_joint,maxiter=150)
        flexible=ShapeMultiSphereCPEPS(p,L=4,beta=4.,poles=(4.,16.))
        start_shape=[np.log(base['alpha0']),0.,*np.log(base['lambdas'])]
        shape=flexible.optimize(power=14,seed=71,start=start_shape,maxiter=220)
        seeds=(1123,2141,4153)
        base_val=validation(model,base['theta'],17,seeds)
        shape_val=validation(flexible,shape['theta'],17,seeds)
        add('joint_base_R1',model,base,base_val)
        add('joint_shape_R1',flexible,shape,shape_val)
        differences=np.array([s['energy']-b['energy'] for s,b in zip(shape_val['rows'],base_val['rows'])])
        pair=dict(R=1.,L=4,auxiliary_poles=[4.,16.],shape_minus_base_energy=float(differences.mean()),
                  paired_energy_difference_se=float(differences.std(ddof=1)/np.sqrt(len(differences))),
                  base_energy=base_val['energy_mean'],shape_energy=shape_val['energy_mean'],
                  base_binder=base_val['binder_mean'],shape_binder=shape_val['binder_mean'],
                  base_odd_ratios=base_val['odd_ratio_mean'],shape_odd_ratios=shape_val['odd_ratio_mean'],
                  rho=shape['rho'],optimizer_power=14,validation_power=17,validation_seeds=list(seeds))
        result['joint_confirmation']=pair
        save()
        print(json.dumps({'joint_confirmation':pair}),flush=True)
    save()


if __name__=="__main__":main()
