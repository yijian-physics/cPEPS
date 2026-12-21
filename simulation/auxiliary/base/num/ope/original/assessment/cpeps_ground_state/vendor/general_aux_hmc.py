"""Independent direct HMC contraction of a frozen nonlinear sphere cPEPS.

The target is exp[-|z|^2/2-S(z)] in the same exactly absorbed Gaussian
coordinates as FullControlSOS. The HMC expectation uses no importance weights
and no Gaussian control. Every physical insertion is the conditional insertion
returned by arrays. Exact Gaussian rotations and nonlinear kicks are followed
by a full Metropolis accept/reject step.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,time,resource
from pathlib import Path
import numpy as np
from general_auxiliary import FullControlSOS


def integrate(model,theta,z,momentum,step,steps):
    q=z.copy();p=momentum.copy()
    potential,grad=model.action_and_grad_z(q,theta)
    p-=.5*step*grad
    cosine,sine=np.cos(step),np.sin(step)
    for k in range(steps):
        oldq=q
        q=cosine*q+sine*p
        p=cosine*p-sine*oldq
        potential,grad=model.action_and_grad_z(q,theta)
        p-=step*(.5 if k==steps-1 else 1.)*grad
    return q,p,potential


def trajectory(model,theta,z,step,steps,rng):
    momentum=rng.normal(size=z.shape)
    old_s,_=model.action_and_grad_z(z,theta)
    old_h=.5*np.sum(z*z+momentum*momentum,axis=(1,2,3))+old_s
    q,p,s=integrate(model,theta,z,momentum,step,steps)
    new_h=.5*np.sum(q*q+p*p,axis=(1,2,3))+s
    delta=new_h-old_h
    probability=np.exp(np.minimum(0.,-delta))
    probability=np.where(np.isfinite(probability),probability,0.)
    accepted=rng.random(len(z))<probability
    return np.where(accepted[:,None,None,None],q,z),accepted,probability,delta


def observations(model,theta,z):
    a=model.arrays(z,theta,observables=True)
    return np.stack([a['m2'],a['m4'],a['e'],a['m'][:,0],a['normal2'],a['normal4']],axis=-1)


def summarize(mean):
    m2,m4,e,m,n2,n4=mean
    return dict(phi00_second=float(m2),phi00_fourth=float(m4),binder=float(1-m4/(3*m2*m2)),
                energy=float(e),phi00_mean=float(m),normal2=float(n2),normal4=float(n4))


def block_statistics(obs,size):
    draws,chains,nobs=obs.shape
    nb=draws//size
    block=obs[:nb*size].reshape(nb,size,chains,nobs).mean(axis=1).reshape(nb*chains,nobs)
    mean=block.mean(axis=0);point=summarize(mean)
    jack=[summarize((len(block)*mean-b)/(len(block)-1)) for b in block]
    errors={k:float(np.sqrt((len(block)-1)*np.mean((np.array([j[k] for j in jack])-np.mean([j[k] for j in jack]))**2))) for k in point}
    biascorrected={k:float(len(block)*point[k]-(len(block)-1)*np.mean([j[k] for j in jack])) for k in point}
    return dict(block_size_trajectories=size,blocks_per_chain=nb,total_blocks=len(block),
                point_estimate=point,standard_error=errors,jackknife_bias_corrected=biascorrected)


def diagnostic(series):
    """Split-chain Rhat and initial positive monotone paired-ACF IAT.

    Series has time,chain shape. No assumption that individual trajectories
    are independent. Pairing starts at lag zero; tau>=1 is conservative.
    """
    series=np.asarray(series);n,c=series.shape
    half=n//2
    split=np.concatenate([series[:half],series[-half:]],axis=1)
    W=np.mean(np.var(split,axis=0,ddof=1));B=half*np.var(np.mean(split,axis=0),ddof=1)
    rhat=float(np.sqrt(((half-1)/half*W+B/half)/W)) if W>0 else 1.
    centered=series-series.mean(axis=0)
    ft=np.fft.rfft(centered,n=2*n,axis=0)
    acov=np.fft.irfft(ft.conj()*ft,n=2*n,axis=0)[:n].mean(axis=1)
    acov/=np.arange(n,0,-1)
    rho=acov/acov[0]
    pairs=rho[:2*(n//2)].reshape(-1,2).sum(axis=1)
    good=np.where(pairs<=0)[0]
    end=int(good[0]) if len(good) else len(pairs)
    positive=np.minimum.accumulate(pairs[:end])
    tau=float(max(1.,-1+2*np.sum(positive)))
    return dict(split_Rhat=rhat,integrated_autocorrelation_trajectories=tau,
                effective_samples=float(n*c/tau),acf_first_12=rho[:12].tolist(),
                positive_pair_window_lag=2*end)


def checks(model,theta,rng):
    z=rng.normal(size=(3,2,model.channels,model.n));p=rng.normal(size=z.shape)
    direction=rng.normal(size=z.shape);eps=1e-6
    s,g=model.action_and_grad_z(z,theta)
    plus=model.action_and_grad_z(z+eps*direction,theta)[0]
    minus=model.action_and_grad_z(z-eps*direction,theta)[0]
    analytic=np.sum(g*direction,axis=(1,2,3))
    q,p1,s1=integrate(model,theta,z,p,.17,9)
    back,pback,sback=integrate(model,theta,q,-p1,.17,9)
    a=model.arrays(z,theta,observables=True)
    tick=time.perf_counter()
    for _ in range(100):model.action_and_grad_z(z,theta)
    dt=(time.perf_counter()-tick)/100
    result=dict(action_gradient_directional_FD_max_absolute_error=float(np.max(abs((plus-minus)/(2*eps)-analytic))),
                action_arrays_max_absolute_error=float(np.max(abs(a['S']-s))),
                deterministic_trajectory_reversibility_position_max_error=float(np.max(abs(back-z))),
                deterministic_trajectory_reversibility_momentum_max_error=float(np.max(abs(pback+p))),
                profile_chains=3,profile_action_gradient_seconds=dt)
    assert result['action_gradient_directional_FD_max_absolute_error']<1e-6
    assert result['action_arrays_max_absolute_error']<1e-10
    assert result['deterministic_trajectory_reversibility_position_max_error']<1e-10
    assert result['deterministic_trajectory_reversibility_momentum_max_error']<1e-10
    return result


def run(args):
    started=time.perf_counter();record=json.loads(Path(args.input).read_text())
    model,theta=FullControlSOS.from_record(record['model']);model.freeze_parameters(theta)
    rng=np.random.default_rng(args.seed)
    check=checks(model,theta,rng);print(json.dumps(dict(checks=check)),flush=True)
    # Independent RNG coordinates/momenta; scale only slow plus-sector zero
    # modes to disperse initial magnetization without huge UV action.
    z=rng.normal(size=(args.chains,2,model.channels,model.n))
    scales=np.linspace(.5,2.,args.chains);z[:,0,:,0]*=scales[:,None]
    step=args.step;history=[]
    for i in range(args.burn):
        nsteps=int(rng.integers(max(2,args.steps-2),args.steps+3))
        z,acc,prob,delta=trajectory(model,theta,z,step,nsteps,rng)
        if i<args.burn//2:
            step=float(np.clip(step*np.exp(.3*(prob.mean()-.85)/np.sqrt(i+10)),.01,.45))
        if (i+1)%100==0:
            history.append(dict(burn=i+1,step_size=step,acceptance_probability=float(prob.mean()),
                                conditional_mean=float(observations(model,theta,z)[:,3].mean())))
            print(json.dumps(history[-1]),flush=True)
    obs=np.empty((args.draws,args.chains,6));accepted=np.zeros(args.chains,dtype=int)
    probability_sum=np.zeros(args.chains);delta_max=0.;bad=0
    for i in range(args.draws):
        nsteps=int(rng.integers(max(2,args.steps-2),args.steps+3))
        z,acc,prob,delta=trajectory(model,theta,z,step,nsteps,rng)
        accepted+=acc;probability_sum+=prob
        bad+=int(np.count_nonzero(~np.isfinite(delta)))
        delta_max=max(delta_max,float(np.max(abs(delta))))
        obs[i]=observations(model,theta,z)
        if (i+1)%1024==0:
            interim=block_statistics(obs[:i+1],64)
            print(json.dumps(dict(draws=i+1,seconds=time.perf_counter()-started,
                                  binder=interim['point_estimate']['binder'],
                                  binder_SE=interim['standard_error']['binder'],
                                  acceptance=float(accepted.mean()/(i+1)))),flush=True)
    mean=obs.mean(axis=(0,1));m2,m4=mean[:2]
    influence=2*m4/(3*m2**3)*(obs[:,:,0]-m2)-(obs[:,:,1]-m4)/(3*m2*m2)
    diagnostics={name:diagnostic(obs[:,:,j]) for j,name in enumerate(['phi00_second','phi00_fourth','energy','phi00_mean','normal2','normal4'])}
    diagnostics['binder_linearized']=diagnostic(influence)
    output=dict(status='direct_HMC_completed',purpose='Independent contraction check at a frozen variational state; no energy or CFT fitting',
        input=str(Path(args.input).resolve()),model=model.parameter_metadata(theta),
        target='exp[-sum(z*z)/2-S(z)] in exact quadratic-absorbed coordinates',
        observations='Raw conditional physical insertions; no importance weighting or Gaussian-control subtraction',
        seed=args.seed,chains=args.chains,initial_plus_zero_mode_scales=scales.tolist(),
        burn_trajectories=args.burn,adaptation_trajectories=args.burn//2,
        measurement_trajectories_per_chain=args.draws,thinning=1,
        trajectory_steps_range=[max(2,args.steps-2),args.steps+2],
        initial_step_size=args.step,final_step_size=step,burn_history=history,
        checks=check,acceptance_by_chain=(accepted/args.draws).tolist(),
        acceptance_probability_by_chain=(probability_sum/args.draws).tolist(),
        nonfinite_energy_changes=bad,max_absolute_HMC_energy_change=delta_max,
        diagnostics=diagnostics,chain_estimates=[summarize(obs[:,j].mean(axis=0)) for j in range(args.chains)],
        blocks={str(b):block_statistics(obs,b) for b in [16,32,64,128,256,512] if args.draws//b>=2},
        wall_seconds=time.perf_counter()-started,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    output['conditional_zero_mode_sign_flip_fraction']=float(np.mean(obs[1:,:,3]*obs[:-1,:,3]<0))
    output['half_run_estimates']=[summarize(part.mean(axis=(0,1))) for part in np.array_split(obs,2)]
    if 'validation' in record and 'summary' in record['validation']:
        qmc=record['validation']['summary'];hmc=output['blocks']['128']
        comparisons={}
        for key in ['binder','energy','phi00_second','phi00_fourth']:
            diff=hmc['point_estimate'][key]-qmc[key]['mean']
            error=float(np.hypot(hmc['standard_error'][key],qmc[key]['SE']))
            comparisons[key]=dict(HMC_minus_QMC=float(diff),combined_standard_error=error,
                                  difference_over_combined_SE=float(diff/error))
        output['frozen_state_QMC_comparison']=comparisons
        output['scope']='Independent sampling/control check using shared exact conditional physical insertions; not an independent Hamiltonian or variational convergence check.'
        output['scientific_status']='HMC agrees with frozen-state QMC within reported sampling uncertainty' if all(abs(x['difference_over_combined_SE'])<2 for x in comparisons.values()) else 'HMC and QMC difference requires further investigation'
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(out.with_suffix('.npz'),observations=obs,final_z=z)
    print(json.dumps(dict(output=str(out),wall_seconds=output['wall_seconds'],summary=output['blocks']['128'],diagnostics=diagnostics)),flush=True)
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default=str(Path(__file__).parent/'results/general_full2_R15_L6_block.json'))
    parser.add_argument('--output',default=str(Path(__file__).parent/'results/general_aux_hmc_R15_L6.json'))
    parser.add_argument('--chains',type=int,default=12)
    parser.add_argument('--burn',type=int,default=600)
    parser.add_argument('--draws',type=int,default=8192)
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--step',type=float,default=.20)
    parser.add_argument('--seed',type=int,default=37511)
    run(parser.parse_args())
