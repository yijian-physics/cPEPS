"""Targeted connected Phi^2 shells, as an optional observer only.

The immutable CriticalEvaluator is extended without changing its energy,
elementary observables, or sampling measure.  Phi=A^-1 phi.  Only composite
shells l=0,1,2 and their ensemble zero-shell mean are added.  The source-zero
coordinate is integrated exactly by the inherited M0,M1,M2,M4 matrices.

Raw rows omit the spatially constant conditional Gaussian variance in Phi^2.
That constant cancels exactly after the ENSEMBLE disconnected subtraction.
Never subtract a mean separately in each row, chain, or scramble.  Connected
normal-ordered Phi^2 has the same covariance, since normal ordering also
changes the operator by a constant.

The full filtered conditional covariance K excludes the zero mode, already
included in Mn.  K*G needs modes only through Laux+2.  K^2 includes the saved
Gaussian tail through T, exact low/high boundary terms through T+2, and an
explicit deterministic bound for the remaining high/high contribution.
This bound concerns the observer's Gaussian completion; it is not a bound on
variational-state error, auxiliary truncation, or physical cutoff effects.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from engine_core import (CriticalEvaluator, from_record, predict, pool, canon,
                         source_dependencies, sha)

COMPOSITE_NAMES = ['composite_reduced_mean_00'] + [
    'composite_reduced_power_l'+str(l) for l in range(3)]


def low_shell_product(k, g, area):
    """l=0,1,2 spectrum of two isotropic kernels with per-m spectra k,g.

    K(z)=sum_l (2l+1) k_l P_l(z)/area, and similarly for G.  The result
    satisfies K*G=sum_l (2l+1) result_l P_l/area.  Arrays are zero padded.
    These closed forms follow from z P_l and z^2 P_l recurrences.
    """
    k=np.asarray(k,float);g=np.asarray(g,float);area=float(area)
    if k.ndim!=1 or g.ndim!=1 or area<=0:
        raise ValueError('One-dimensional spectra and positive area required')
    n=max(len(k),len(g));a=np.zeros(n);b=np.zeros(n)
    a[:len(k)]=k;b[:len(g)]=g
    ell=np.arange(n,dtype=float)
    out=np.zeros(3)
    out[0]=np.sum((2*ell+1)*a*b)
    j=ell[:-1]
    out[1]=np.sum((j+1)*(a[:-1]*b[1:]+a[1:]*b[:-1]))
    diagonal=ell*(ell+1)*(2*ell+1)/((2*ell-1)*(2*ell+3))
    out[2]=np.sum(diagonal*a*b)
    j=ell[:-2];off=1.5*(j+1)*(j+2)/(2*j+3)
    out[2]+=np.sum(off*(a[:-2]*b[2:]+a[2:]*b[:-2]))
    return out/area


def product_weights(k, last_g_shell, area):
    """Linear map from a finite spectrum g to the three product shells."""
    k=np.asarray(k,float);last_g_shell=int(last_g_shell)
    if last_g_shell<0 or len(k)<last_g_shell+3:
        raise ValueError('K must be available through the last G shell + 2')
    j=np.arange(last_g_shell+1,dtype=float);idx=np.arange(last_g_shell+1)
    out=np.zeros((3,last_g_shell+1))
    out[0]=(2*j+1)*k[idx]
    out[1]=(j+1)*k[idx+1]
    out[1,1:]+=j[1:]*k[idx[1:]-1]
    diagonal=j*(j+1)*(2*j+1)/((2*j-1)*(2*j+3))
    out[2]=diagonal*k[idx]+1.5*(j+1)*(j+2)/(2*j+3)*k[idx+2]
    out[2,2:]+=1.5*j[2:]*(j[2:]-1)/(2*j[2:]-1)*k[idx[2:]-2]
    return out/float(area)


def conditional_covariance_completion(model, gaussian):
    """The inherited full K spectrum, its K^2 completion and rigorous tail.

    For l>T, alpha(q_l)>=alpha(q_(T+1)) by positive rational residues.
    Thus k_l <= C/[l^2(l+1)^2], C=Lambda^4 R^4/(2 alpha_min).
    The decreasing summand obeys
      sum_(l>T) (2l+1) k_l^2 <= C^2/[3 T^3(T+1)^3].
    Once the finite low/high cross term is included, |P_l|<=1 bounds each
    omitted high/high product shell by that sum/area.  Positive Gaunt
    coefficients make these three omitted contributions nonnegative.
    """
    m=model;a=gaussian;T=int(m.lt[-1]);L=int(m.L)
    if m.physical_projection or getattr(m,'K',None) is not None:
        raise ValueError('This observer requires the full physical Gaussian tail')
    if T<max(L+2,3) or not np.array_equal(m.lt,np.arange(T+1)):
        raise ValueError('Contiguous Gaussian tail through at least Laux+2 required')
    poles=np.asarray(a.get('transformed_poles'),float)
    residues=np.asarray(m.residues,float)
    if poles.shape!=residues.shape or np.any(poles<=0) or np.any(residues<=0):
        raise ValueError('Positive rational poles/residues are required for the tail bound')
    def alpha(ell):
        ell=np.asarray(ell,float);q=ell*(ell+1)/m.p.R**2
        return m.p.Lam-np.sum(residues/(q[...,None]+poles),axis=-1)
    expected=alpha(m.lt[L+1:])
    actual=np.asarray(a['at'][L+1:],float)
    discrepancy=float(np.max(abs(expected-actual)/(1+abs(actual))))
    if discrepancy>2e-12:
        raise ValueError('Saved high-mode Gaussian kernel differs from the bounded rational kernel')
    k=np.asarray(m.Ft**2/(2*a['at']),float).copy()
    retained=np.arange(L+1,dtype=int)
    k[:L+1]=m.Ft[:L+1]**2/(2*a['B'][retained**2])
    k[0]=0.
    extra_l=np.array([T+1,T+2],dtype=float);alpha_extra=alpha(extra_l)
    if np.any(alpha_extra<=0) or np.any(k<0) or not np.all(np.isfinite(k)):
        raise ValueError('Conditional Gaussian covariance is not positive and finite')
    q=extra_l*(extra_l+1)/m.p.R**2
    extra=(1+q/m.p.Lam**2)**-2/(2*alpha_extra)
    full=np.r_[k,extra]
    low=np.r_[k,0.,0.];high=np.r_[np.zeros(T+1),extra]
    finite=low_shell_product(k,k,m.area)
    boundary=2*low_shell_product(low,high,m.area)
    completed=finite+boundary
    C=m.p.Lam**4*m.p.R**4/(2*float(alpha_extra[0]))
    square_sum_bound=C*C/(3*float(T)**3*float(T+1)**3)
    shell_bound=square_sum_bound/m.area
    metadata=dict(
        version=1,field='Phi=A^-1 phi',composite='connected Phi^2',
        shell_convention='P_l=<sum_m |(Phi^2)_lm|^2>/(2l+1), ensemble connected at l=0',
        elementary_sqrt_A_division=False,zero_mode_in_K=False,
        Gaussian_tail_cutoff=T,auxiliary_L=L,
        K_low_shells=k[:3].tolist(),K2_finite_shells=finite.tolist(),
        K2_exact_low_high_boundary_shells=boundary.tolist(),
        K2_completed_shells=completed.tolist(),
        high_alpha_lower_bound=float(alpha_extra[0]),
        rational_tail_kernel_max_scaled_error=discrepancy,
        high_K_squared_degeneracy_sum_upper_bound=float(square_sum_bound),
        K2_remaining_per_shell_interval=[0.,float(shell_bound)],
        composite_P_remaining_per_shell_interval=[0.,float(2*shell_bound)],
        composite_D_absolute_tail_bound=float(2*shell_bound),
        completion_scope='Known Gaussian complement of this variational state only',
        disconnected_subtraction='After ensemble averaging; never within individual rows or scrambles',
        pure_epsilon_or_epsilon_prime_operator=False)
    return full,completed,metadata


class CompositeShellEvaluator(CriticalEvaluator):
    """Optional targeted observer, compatible with both QMC and direct HMC rows."""
    def _prepare(self):
        super()._prepare()
        if self.m.L<2:raise ValueError('Composite shells 0,1,2 require Laux>=2')
        self._composite_k,self._composite_kk,self.composite_metadata=conditional_covariance_completion(self.m,self.a)
        self._composite_kg_weights=product_weights(self._composite_k,self.m.L,self.m.area)
        self._composite_low_ids=[np.flatnonzero(self.m.ell==l) for l in range(3)]
        self._composite_Yw=(self.m.Y[:9]*self.m.w).T
        self.names+=COMPOSITE_NAMES

    def _composite_rows(self,mode_means,nr,x1,x2,x4):
        """Source-matrix rows for supplied nonzero filtered means a_lm.

        This helper has no sampling/action dependence and is also used by
        deterministic Gaussian fixtures. mode_means[:,0] must be zero.
        """
        m=self.m;mode_means=np.asarray(mode_means,float)
        if mode_means.shape[1]!=m.n or np.any(mode_means[:,0]!=0):
            raise ValueError('Nonzero filtered conditional means with zero l=0 entry required')
        f=mode_means@m.Y;b=(f*f)@self._composite_Yw
        mean00=b[:,0,None,None]*nr+x2/np.sqrt(m.area)
        powers=np.zeros((len(mode_means),m.L+1))
        for l in range(1,m.L+1):
            powers[:,l]=np.sum(mode_means[:,m.ell==l]**2,axis=1)/(2*l+1)
        kg_scalar=powers@self._composite_kg_weights.T
        outputs=[]
        for l,ids in enumerate(self._composite_low_ids):
            q=np.sum(b[:,ids]**2,axis=1)[:,None,None]*nr/(2*l+1)
            if l==0:
                q+=2*b[:,0,None,None]*x2/np.sqrt(m.area)+x4/m.area
            else:
                cross=np.sum(mode_means[:,ids]*b[:,ids],axis=1)/(2*l+1)
                q+=4*cross[:,None,None]*x1/np.sqrt(m.area)
                q+=4*powers[:,l,None,None]*x2/m.area
            kg=kg_scalar[:,l,None,None]*nr+self._composite_kg_weights[l,0]*x2
            q+=4*kg+2*self._composite_kk[l]*nr
            outputs.append(q)
        return np.stack([mean00]+outputs,axis=1)

    def _augment(self,rows,z,x1):
        prefix=super()._augment(rows,z,x1)
        T=np.einsum('nij,bjn->bin',self.a['chol'],z[:,0])
        means=np.sum(self.m.gamma*T,axis=1)/(np.sqrt(2)*self.a['B'])*self.m.F
        means[:,0]=0.
        added=self._composite_rows(means,rows[:,0],x1,rows[:,2],rows[:,3])
        return np.concatenate([prefix,added],axis=1)

    def evaluate(self,z,*,coefficients=None,row_matrices=False):
        result=super().evaluate(z,coefficients=coefficients,row_matrices=row_matrices)
        result['composite_metadata']=dict(self.composite_metadata)
        return result

    def direct_rows(self,z):
        result=super().direct_rows(z)
        result['composite_metadata']=dict(self.composite_metadata)
        return result


def composite_evaluator(state,*,order=192,angles=None,shell_max=4,batch=64):
    """Construct without changing the saved state or any frozen evaluator."""
    model,_=from_record(state['model'])
    return CompositeShellEvaluator(model,state['theta'],state['omega'],
        order=order,angles=angles,shell_max=shell_max,batch=batch)


def pool_composite(results):
    """Preserve a checked common Gaussian-completion record when pooling."""
    if not results:raise ValueError('No composite results to pool')
    metadata=results[0].get('composite_metadata')
    if metadata is None or any(canon(r.get('composite_metadata'))!=canon(metadata) for r in results):
        raise ValueError('Composite completion metadata missing or differs')
    out=pool(results);out['composite_metadata']=dict(metadata)
    return out


def composite_observables(result,coefficients,*,metadata=None):
    """Ratios after pooled expectations; no statistical gate is claimed here."""
    values=predict(result,coefficients)
    mean00=float(values[COMPOSITE_NAMES[0]])
    raw=np.array([values[n] for n in COMPOSITE_NAMES[1:]],float)
    connected=raw.copy();connected[0]-=mean00*mean00
    differences=connected[:-1]-connected[1:]
    ratio=float(differences[1]/differences[0]) if differences[0]!=0 else None
    meta=result.get('composite_metadata') if metadata is None else metadata
    tail_interval=None;bound=None
    if meta is not None:
        bound=float(meta['composite_D_absolute_tail_bound'])
        if differences[0]>bound:
            candidates=[(differences[1]+s*bound)/(differences[0]+t*bound)
                        for s in (-1,1) for t in (-1,1)]
            tail_interval=[float(min(candidates)),float(max(candidates))]
    return dict(composite_mean_00_reduced=mean00,
        composite_P_reduced_uncentered=raw.tolist(),composite_P_connected=connected.tolist(),
        composite_D=differences.tolist(),composite_QD0=ratio,
        Gaussian_tail_D_absolute_bound=bound,Gaussian_tail_only_QD0_interval=tail_interval,
        disconnected_subtraction='Ensemble mean squared after pooling',
        denominator_guard_required=True,statistical_uncertainty_included=False,
        pure_epsilon_or_epsilon_prime_operator=False)


def composite_dependencies():
    path=Path(__file__).resolve();out=source_dependencies()
    out[str(path.relative_to(path.parents[1]))]=sha(path)
    return out
