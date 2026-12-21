"""Gaussian-only controls for fixed-source cPEPS energy ratios.

This extends, without changing, the frozen source_matrix evaluator. One exact
Gaussian polynomial control is computed from the same seven-node evaluations.
It is valid under the Gaussian Sobol proposal, NOT under auxiliary HMC.
All coefficients are fitted on separate pilot coordinates and then frozen.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys, time, hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'vendor'))
from source_matrix import SourceMatrixEvaluator, predict, hamiltonian_signature
from optimizer_qmc import gaussian_energy_mean
from optimizer_validation import _fit_controls


class GaussianControlEvaluator(SourceMatrixEvaluator):
    """Source matrices plus exact conditional Gaussian base-energy control."""
    def values(self,z):
        result=super().values(z)
        self._last_polynomial_values=result
        return result

    def _batch(self,z,coefficients=None,row_matrices=False):
        self._last_polynomial_values=None
        result=super()._batch(z,coefficients,row_matrices)
        on=self._last_polynomial_values.reshape(7,len(z),-1)
        # E_const is sextic in the integrated standard normal u. The other
        # potential coefficients are independent of u. Integrating physical
        # x conditional on u and then u gives variance scale**2.
        gaussian_weights=self.interp[6].T@self.w
        constant=on[1]@gaussian_weights
        quadratic=on[4,:,3]*self.scale**2
        quartic=self.m.p.g/(24*self.m.area)*3*self.scale**4
        q=constant+quadratic+quartic
        self._gaussian_control_parts.append(q)
        return result

    def evaluate(self,z,*,coefficients=None,row_matrices=True):
        self._gaussian_control_parts=[]
        result=super().evaluate(z,coefficients=coefficients,row_matrices=row_matrices)
        q=np.concatenate(self._gaussian_control_parts)
        known=gaussian_energy_mean(self.model,self.theta,energy_mode='raw')
        result.update(gaussian_control=q,known_gaussian_control=float(known),
            gaussian_control_mean=float(q.mean()),
            gaussian_control_error=float(q.mean()-known),
            control_proposal='Gaussian Sobol only; invalid under base-target HMC',
            extra_expensive_polynomial_evaluations=0)
        return result


def source_ratio_rows(result,coefficients):
    """Fixed-source ratio and its centered per-coordinate influence."""
    if 'row_matrices' not in result:raise ValueError('Pilot requires row_matrices=True')
    c=np.asarray(coefficients,float)
    rows=np.asarray(result['row_matrices'])
    norm=np.einsum('i,bij,j->b',c,rows[:,0],c)
    numerator=np.einsum('i,bij,j->b',c,rows[:,1],c)
    mean_norm=float(norm.mean())
    if mean_norm<=0:raise ValueError('Nonpositive source norm')
    energy=float(numerator.mean()/mean_norm)
    influence=(numerator-energy*norm)/mean_norm
    probability=np.maximum(norm,0.)/np.sum(norm)
    return dict(energy=energy,influence=influence,norm=norm,
        source_mean_norm=mean_norm,source_ess_fraction=float(1/(len(norm)*(probability@probability))),
        source_maximum_normalized_weight=float(probability.max()))


def fit_paired_controls(old,old_coefficients,new,new_coefficients,*,pilot_seed=None,pilot_power=None):
    """Fit individual and paired old/difference controls on a disjoint pilot.

    The fit is standardized with ridge/eigen guards inherited from the tested
    original oracle. It minimizes the Gaussian pointwise influence variance;
    independent-scramble variance need not improve and must be reported.
    """
    a=source_ratio_rows(old,old_coefficients);b=source_ratio_rows(new,new_coefficients)
    qa=np.asarray(old['gaussian_control']);qb=np.asarray(new['gaussian_control'])
    if len(qa)!=len(qb):raise ValueError('Common Gaussian pilot coordinates required')
    individuals=[_fit_controls(r['influence'],q[:,None]) for r,q in [(a,qa),(b,qb)]]
    paired=_fit_controls(b['influence']-a['influence'],np.column_stack([qa,qb-qa]))
    return dict(individual=individuals,paired=paired,control_basis=['q_old','q_new-q_old'],
        old_coefficients=np.asarray(old_coefficients).tolist(),new_coefficients=np.asarray(new_coefficients).tolist(),
        known_gaussian_controls=[float(old['known_gaussian_control']),float(new['known_gaussian_control'])],
        pilot_seed=pilot_seed,pilot_power=pilot_power,pilot_rows=len(qa),
        pilot_source_ess=[a['source_ess_fraction'],b['source_ess_fraction']],
        use='Frozen coefficients for fresh Gaussian Sobol source-energy ratios only',
        not_applicable_to='Interacting HMC measure',
        coefficient_fit_scope='Separate pilot; pointwise influence fit is not a guarantee of scrambled-QMC variance reduction')


def apply_paired_controls(old,old_coefficients,new,new_coefficients,controls):
    a=source_ratio_rows(old,old_coefficients);b=source_ratio_rows(new,new_coefficients)
    if not np.array_equal(old_coefficients,controls['old_coefficients']) or not np.array_equal(new_coefficients,controls['new_coefficients']):
        raise ValueError('Source coefficients changed after pilot freeze')
    known=np.array([old['known_gaussian_control'],new['known_gaussian_control']])
    if not np.allclose(known,controls['known_gaussian_controls'],rtol=1e-13,atol=1e-13):
        raise ValueError('Gaussian control mean changed after pilot freeze')
    error=np.array([old['gaussian_control_error'],new['gaussian_control_error']])
    raw=np.array([a['energy'],b['energy']])
    individual=np.array([float(x['coefficients'][0]) for x in controls['individual']])
    corrected=raw-individual*error
    paired_error=np.array([error[0],error[1]-error[0]])
    delta_raw=float(raw[1]-raw[0])
    delta=float(delta_raw-paired_error@np.asarray(controls['paired']['coefficients']))
    return dict(raw_energies=raw,controlled_energies=corrected,
        delta_energy_raw=delta_raw,delta_energy_paired_control=delta,
        delta_energy_individual_control=float(corrected[1]-corrected[0]),
        gaussian_control_errors=error,gaussian_control_means=[old['gaussian_control_mean'],new['gaussian_control_mean']],
        source_ess_fraction=[a['source_ess_fraction'],b['source_ess_fraction']],
        source_maximum_normalized_weight=[a['source_maximum_normalized_weight'],b['source_maximum_normalized_weight']],
        source_means=[a['source_mean_norm'],b['source_mean_norm']],
        conditional_quadrature_orders=[old['order'],new['order']],
        sampling_scope='A single common-coordinate independent scramble; uncertainty requires replicate variation')


def evaluate_pair(old_evaluator,new_evaluator,power,seed,old_coefficients,new_coefficients):
    if hamiltonian_signature(old_evaluator.model)!=hamiltonian_signature(new_evaluator.model):
        raise ValueError('Physical Hamiltonians differ')
    if old_evaluator.model.channels!=new_evaluator.model.channels or old_evaluator.model.sample_bits!=new_evaluator.model.sample_bits:
        raise ValueError('Incompatible common Gaussian coordinates')
    generator=max([old_evaluator.model,new_evaluator.model],key=lambda x:x.n)
    z=generator.samples(int(power),int(seed))
    old=old_evaluator.evaluate(z[...,:old_evaluator.m.n],coefficients=old_coefficients,row_matrices=True)
    new=new_evaluator.evaluate(z[...,:new_evaluator.m.n],coefficients=new_coefficients,row_matrices=True)
    digest=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
    for item in [old,new]:item.update(seed=int(seed),power=int(power),common_coordinate_sha256=digest)
    return old,new


def paired_replicate(old_evaluator,new_evaluator,power,seed,controls):
    if int(seed)==controls.get('pilot_seed'):raise ValueError('Production seed reuses the control pilot')
    ca,cb=np.asarray(controls['old_coefficients']),np.asarray(controls['new_coefficients'])
    old,new=evaluate_pair(old_evaluator,new_evaluator,power,seed,ca,cb)
    result=apply_paired_controls(old,ca,new,cb,controls)
    result.update(seed=int(seed),power=int(power),common_coordinate_sha256=old['common_coordinate_sha256'],
        theta_old=old_evaluator.theta,theta_new=new_evaluator.theta,
        evaluation_seconds=old['wall_seconds']+new['wall_seconds'],
        Gaussian_control_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return result
