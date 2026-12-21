"""Full-interaction Gaussian zero-mode quadrature for sphere cPEPS energies.

One Gaussian plus-sector zero-mode coordinate is integrated by positive
Gauss-Hermite quadrature. The remaining Gaussian coordinates use randomized
Sobol nets; exp(-S) is retained in both numerator and normalization. An exact
Gaussian rotation can align the integrated coordinate with the conditional
physical zero-mode mean. Quadrature order and stochastic error are distinct.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import logsumexp,roots_hermitenorm
from scipy.stats import t as student_t
from optimizer_gradients import evaluate_samples
from optimizer_qmc import gaussian_energy_mean
from optimizer_validation import load_state,physical_signature,state_record


def zero_mode_direction(model,theta):
    """Unit vector in the two plus Gaussian zero-mode coordinates along m0."""
    model.freeze_parameters(theta)
    core=model.inner if hasattr(model,'inner') else model
    base=model.split(theta)[0] if hasattr(model,'inner') else theta
    a=core.gaussian(base[0])
    vector=core.gamma[:,0] @ a['chol'][0]/(np.sqrt(2.)*a['B'][0])
    norm=np.linalg.norm(vector)
    if not np.isfinite(norm) or norm<=0:raise ValueError('No finite physical zero-mode direction')
    return vector/norm


def conditional_insertions(model,theta,z,*,order=16,alignment='m0',batch_rest=64,
                           batch_size=1024,moments=True,polynomial=False):
    """Conditional Gaussian norm, physical insertions, and Gaussian controls.

    z has ordinary whitened-coordinate shape (samples,2,fields,harmonics).
    Its first plus zero-mode Gaussian coordinate is discarded and replaced by
    quadrature nodes; the other zero-mode coordinate supplies the orthogonal
    direction after rotation. Returned rows correspond to the remaining QMC
    configurations, with log_norm providing their full interacting weights.
    """
    z=np.asarray(z,dtype=float)
    if z.ndim!=4 or z.shape[1]!=2 or z.shape[2]!=2:
        raise ValueError('Expected samples x 2 replicas x 2 fields x harmonics')
    if order<2:raise ValueError('Need at least two Gauss-Hermite nodes')
    if alignment not in ('first','m0'):raise ValueError('alignment must be first or m0')
    nodes,weights=roots_hermitenorm(order);weights=weights/np.sqrt(2*np.pi)
    evaluation_nodes=3*np.cos(np.pi*(np.arange(7)+.5)/7) if polynomial else nodes
    degrees={'S':4,'e_raw':6,'m2':2,'m4':4}
    if polynomial:
        interpolators={degree:np.linalg.pinv(np.polynomial.chebyshev.chebvander(evaluation_nodes/3,degree))
                       for degree in set(degrees.values())}
        quadrature_basis={degree:np.polynomial.chebyshev.chebvander(nodes/3,degree)
                          for degree in set(degrees.values())}
    evaluations=len(evaluation_nodes)
    direction=np.array([1.,0.]) if alignment=='first' else zero_mode_direction(model,theta)
    orthogonal=np.array([-direction[1],direction[0]])
    output={};started=time.perf_counter();action_min=np.inf;action_max=-np.inf
    insertion_min=np.inf;insertion_max=-np.inf
    for start in range(0,len(z),batch_rest):
        zz=z[start:start+batch_rest];count=len(zz)
        expanded=np.repeat(zz[:,None,:,:,:],evaluations,axis=1)
        perpendicular=zz[:,0,1,0]
        for field in range(2):
            expanded[:,:,0,field,0]=direction[field]*evaluation_nodes[None,:]+orthogonal[field]*perpendicular[:,None]
        arrays=evaluate_samples(model,theta,expanded.reshape(-1,*z.shape[1:]),derivatives=False,
                                energy_mode='raw',observables=moments,batch_size=batch_size)
        def values_at_quadrature(name):
            value=arrays[name].reshape(count,evaluations)
            if polynomial:
                degree=degrees[name]
                value=(value@interpolators[degree].T)@quadrature_basis[degree].T
            return value
        S=values_at_quadrature('S')
        logweight=np.log(weights)[None,:]-S
        log_norm=logsumexp(logweight,axis=1)
        conditional_prob=np.exp(logweight-log_norm[:,None])
        current={'log_norm':log_norm}
        for name in ['e_raw']+(['m2','m4'] if moments else[]):
            value=values_at_quadrature(name)
            current[name]=np.sum(conditional_prob*value,axis=1)
            current['gaussian_'+name]=value@weights
        for key,value in current.items():output.setdefault(key,[]).append(value)
        action_min=min(action_min,float(S.min()));action_max=max(action_max,float(S.max()))
        energy_values=values_at_quadrature('e_raw')
        insertion_min=min(insertion_min,float(energy_values.min()))
        insertion_max=max(insertion_max,float(energy_values.max()))
    result={key:np.concatenate(value) for key,value in output.items()}
    result.update(order=int(order),alignment=alignment,integrated_direction=direction,
                  evaluated_configurations=int(len(z)*evaluations),remaining_configurations=len(z),
                  quadrature_configurations=int(len(z)*order),polynomial_compression=bool(polynomial),
                  action_range=[action_min,action_max],insertion_range=[insertion_min,insertion_max],
                  wall_seconds=time.perf_counter()-started)
    return result


def ordinary_insertions(model,theta,z,*,batch_size=1024,moments=True):
    started=time.perf_counter()
    arrays=evaluate_samples(model,theta,z,derivatives=False,energy_mode='raw',
                            observables=moments,batch_size=batch_size)
    result=dict(log_norm=-arrays['S'],e_raw=arrays['e_raw'],gaussian_e_raw=arrays['e_raw'])
    if moments:
        result.update(m2=arrays['m2'],m4=arrays['m4'],gaussian_m2=arrays['m2'],gaussian_m4=arrays['m4'])
    result.update(order=1,alignment='ordinary',evaluated_configurations=len(z),remaining_configurations=len(z),
                  action_range=[float(arrays['S'].min()),float(arrays['S'].max())],
                  insertion_range=[float(arrays['e_raw'].min()),float(arrays['e_raw'].max())],
                  wall_seconds=time.perf_counter()-started)
    return result


def fit_control(arrays,known):
    log_norm=np.asarray(arrays['log_norm']);weight=np.exp(log_norm-logsumexp(log_norm))*len(log_norm)
    energy=float(np.mean(weight*arrays['e_raw']))
    influence=weight*(arrays['e_raw']-energy)
    control=arrays['gaussian_e_raw']-known
    centered=control-control.mean();variance=float(np.mean(centered**2))
    coefficient=float(np.mean((influence-influence.mean())*centered)/variance) if variance>1e-30 else 0.
    return dict(coefficient=coefficient,pilot_rows=len(weight),known_gaussian_energy=float(known),
                pilot_control_variance=variance)


def measure(arrays,known,control=None):
    log_norm=np.asarray(arrays['log_norm'])
    probability=np.exp(log_norm-logsumexp(log_norm))
    raw=float(probability@arrays['e_raw'])
    gaussian_error=float(np.mean(arrays['gaussian_e_raw'])-known)
    coefficient=0. if control is None else float(control['coefficient'])
    weight_order=np.argsort(probability);tail=max(1,len(probability)//100)
    result=dict(raw_energy=raw,controlled_energy=raw-coefficient*gaussian_error,
                gaussian_energy_error=gaussian_error,control_coefficient=coefficient,
                log_norm_mean=float(logsumexp(log_norm)-np.log(len(log_norm))),
                ess_fraction=float(1/(len(probability)*np.sum(probability**2))),
                maximum_normalized_weight=float(probability.max()),
                top_one_percent_weight_mass=float(probability[weight_order[-tail:]].sum()),
                evaluated_configurations=arrays['evaluated_configurations'],
                remaining_configurations=arrays['remaining_configurations'],
                evaluator_seconds=arrays['wall_seconds'],action_range=arrays['action_range'],
                insertion_range=arrays['insertion_range'])
    if 'm2'in arrays:
        m2=float(probability@arrays['m2']);m4=float(probability@arrays['m4'])
        result.update(m2=m2,m4=m4,binder=1-m4/(3*m2*m2))
    return result


def statistics(values):
    values=np.asarray(values,dtype=float);count=len(values)
    mean=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(count)) if count>1 else None
    interval=None if count<2 else [mean-student_t.ppf(.975,count-1)*se,mean+student_t.ppf(.975,count-1)*se]
    return dict(mean=mean,SE=se,interval_95=interval,replicates=count)


def summarize_rows(rows):
    keys=['raw_energy','controlled_energy','gaussian_energy_error','log_norm_mean','m2','m4','binder']
    out={key:statistics([row[key] for row in rows]) for key in keys if all(key in row for row in rows)}
    out.update(minimum_ess_fraction=min(row['ess_fraction'] for row in rows),
               maximum_top_one_percent_weight_mass=max(row['top_one_percent_weight_mass'] for row in rows),
               evaluator_seconds=sum(row['evaluator_seconds'] for row in rows),
               evaluated_configurations=sum(row['evaluated_configurations'] for row in rows))
    return out


def json_value(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def polynomial_self_check(model,theta,*,power=7,seed=1921898):
    """Compare compressed/direct quadrature on independent, off-fit GH nodes."""
    z=model.samples(power,seed);result={}
    for alignment in ('first','m0'):
        direct=conditional_insertions(model,theta,z,order=32,alignment=alignment)
        poly=conditional_insertions(model,theta,z,order=32,alignment=alignment,polynomial=True)
        errors={key:float(np.max(abs(direct[key]-poly[key])/(1+abs(direct[key]))))
                for key in ('log_norm','e_raw','m2','m4','gaussian_e_raw')}
        if max(errors.values())>=1e-9:raise AssertionError(errors)
        result[alignment]=dict(max_scaled_error=max(errors.values()),errors=errors,
            direct_seconds=direct['wall_seconds'],polynomial_seconds=poly['wall_seconds'])
    return result


def run(args):
    model,theta=load_state(args.state,args.key)
    if args.checks_only:
        result=polynomial_self_check(model,theta)
        Path(args.output).write_text(json.dumps(result,default=json_value,indent=2)+'\n')
        print(json.dumps(result,default=json_value,indent=2));return result
    signature=physical_signature(model)
    known=gaussian_energy_mean(model,theta,energy_mode='raw')
    seeds=[int(args.seed+104729*i) for i in range(args.replicates)]
    if args.pilot_seed in seeds:raise ValueError('Pilot seed must be independent')
    orders=[int(x) for x in args.orders.split(',')];alignments=args.alignments.split(',')
    started=time.perf_counter()
    small=model.samples(8,args.pilot_seed+1)
    profile=conditional_insertions(model,theta,small,order=orders[0],alignment=alignments[0],moments=False,
                                    polynomial=args.polynomial,batch_rest=args.batch_rest)
    profile={key:value for key,value in profile.items() if key not in ('log_norm','e_raw','gaussian_e_raw')}
    print(json.dumps(dict(profile=profile),default=json_value),flush=True)
    methods=[]
    if args.ordinary_power>=0:methods.append(('ordinary',1,args.ordinary_power))
    methods.extend((alignment,order,args.power) for alignment in alignments for order in orders)
    records={}
    for alignment,order,power in methods:
        label='ordinary' if alignment=='ordinary' else f'{alignment}_n{order}'
        pilot_z=model.samples(min(args.pilot_power,power),args.pilot_seed)
        if alignment=='ordinary':pilot=ordinary_insertions(model,theta,pilot_z,moments=False)
        else:pilot=conditional_insertions(model,theta,pilot_z,order=order,alignment=alignment,moments=False,
                                          polynomial=args.polynomial,batch_rest=args.batch_rest)
        control=fit_control(pilot,known)
        rows=[]
        for seed in seeds:
            tick=time.perf_counter();z=model.samples(power,seed)
            arrays=(ordinary_insertions(model,theta,z) if alignment=='ordinary'
                    else conditional_insertions(model,theta,z,order=order,alignment=alignment,
                                                 polynomial=args.polynomial,batch_rest=args.batch_rest))
            row=measure(arrays,known,control);row.update(seed=seed,power=power,order=order,alignment=alignment,
                                                       wall_seconds=time.perf_counter()-tick)
            rows.append(row)
        records[label]=dict(power=power,order=order,alignment=alignment,polynomial_compression=bool(args.polynomial and alignment!='ordinary'),
                            pilot=control,rows=rows,summary=summarize_rows(rows))
        print(json.dumps(dict(method=label,summary=records[label]['summary']),default=json_value),flush=True)
    comparisons={}
    for alignment in alignments:
        ordered=sorted(order for order in orders if f'{alignment}_n{order}' in records)
        for low,high in zip(ordered[:-1],ordered[1:]):
            before=records[f'{alignment}_n{low}']['rows'];after=records[f'{alignment}_n{high}']['rows']
            comparisons[f'{alignment}_n{high}_minus_n{low}']={key:statistics([b[key]-a[key] for a,b in zip(before,after)])
                                                           for key in ('raw_energy','controlled_energy','m2','m4','binder')}
    if 'ordinary'in records:
        ordinary=records['ordinary']['summary']
        for label,record in records.items():
            if label=='ordinary':continue
            record['variance_comparison']={key:dict(
                replicate_variance_gain=(ordinary[key]['SE']/record['summary'][key]['SE'])**2,
                work_normalized_variance_gain=(ordinary[key]['SE']/record['summary'][key]['SE'])**2*
                    ordinary['evaluated_configurations']/record['summary']['evaluated_configurations'],
                time_normalized_variance_gain=(ordinary[key]['SE']/record['summary'][key]['SE'])**2*
                    ordinary['evaluator_seconds']/record['summary']['evaluator_seconds'])
                for key in ('raw_energy','controlled_energy')}
    if physical_signature(model)!=signature:raise RuntimeError('Physical Hamiltonian changed')
    result=dict(purpose=__doc__,state=state_record(model,theta),Hamiltonian=signature,seeds=seeds,
                profile=profile,methods=records,paired_order_differences=comparisons,
                known_gaussian_energy=known,wall_seconds=time.perf_counter()-started,
                independence='Independent scrambled Sobol seeds; frozen Gaussian control on a distinct pilot seed',
                quadrature_scope='Full nonlinear exp(-S); Gauss-Hermite order error separate from scramble sampling error',
                model_selection_uses_HT_or_CFT=False,critical_claim=False)
    Path(args.output).write_text(json.dumps(result,default=json_value,indent=2)+'\n')
    print(json.dumps(dict(output=args.output,wall_seconds=result['wall_seconds'])),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',default='general_strong_benchmark_cached.json')
    parser.add_argument('--key',default='selected_state')
    parser.add_argument('--output',default='results/optimizer_rb_L1_pilot.json')
    parser.add_argument('--power',type=int,default=12)
    parser.add_argument('--ordinary-power',type=int,default=16)
    parser.add_argument('--orders',default='16')
    parser.add_argument('--alignments',default='first,m0')
    parser.add_argument('--replicates',type=int,default=8)
    parser.add_argument('--seed',type=int,default=2026120901)
    parser.add_argument('--pilot-seed',type=int,default=2026120811)
    parser.add_argument('--pilot-power',type=int,default=10)
    parser.add_argument('--polynomial',action='store_true',help='Exact degree4 action/degree6 insertion compression from seven nodes')
    parser.add_argument('--batch-rest',type=int,default=64)
    parser.add_argument('--checks-only',action='store_true')
    run(parser.parse_args())
