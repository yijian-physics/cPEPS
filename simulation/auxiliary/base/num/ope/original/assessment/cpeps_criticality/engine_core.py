"""Physical-H coherent-source engine for the new criticality campaign.

The frozen cPEPS implementation is imported unchanged. Added observers are
physical shell powers and fixed-H0 normal4, not CFT objectives. Each state
record binds the complete auxiliary model, physical Hamiltonian and source
frequencies; callers must freeze optimization/validation seed sets separately.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys,json,hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'cpeps_ground_state'
sys.path[:0]=[str(BASE),str(BASE/'engine'),str(BASE/'vendor')]
from family_refinement import physical_at
from general_auxiliary import FullControlSOS
from general_response import ResponseOptimizedSOS
from source_jobs import from_record
from source_matrix import (SourceMatrixEvaluator,cosine_matrices,pool,predict,
                           solve,atomic_json,jsonable,hamiltonian_signature)
from gaussian_control import GaussianControlEvaluator

LAMBDA=4.;MU=.5
DEFAULT_RBAR=.39721969484937203
DEFAULT_XI=.13230115696998754
MATCH_X=.20877513013376903

def canon(x):return json.dumps(x,default=jsonable,sort_keys=True,separators=(',',':'),allow_nan=False)
def normalize(x):return json.loads(canon(x))
def digest(x):return hashlib.sha256(canon(x).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())

def physical(R,g,rbar=DEFAULT_RBAR,xi=DEFAULT_XI):
    R=float(R)
    if R==5:raise ValueError('R=5 remains reserved until candidate and predictions are frozen')
    if R<=0 or g<=0:raise ValueError('Require positive radius and quartic coupling')
    # The old builder takes the effective polynomial mass m=rbar+xi/R^2,
    # then returns the actual normal-ordered r_R used by the Hamiltonian.
    return physical_at(R,0,float(rbar)+float(xi)/R**2,Lam=LAMBDA,mu=MU,g=float(g))

def model_for(record,p,L):
    b=record.get('base_model',record)
    inner=FullControlSOS(p=p,L=int(L),beta=float(b['beta']),
      specs=b['response_filters'],directions=b['directions'],
      quadratic=b.get('quadratic',True),quadratic_pairs=b.get('quadratic_pairs'),
      D=int(b.get('D',8)),tail=int(b.get('covariance_tail_L',2048)),
      physical_projection=False,sample_bits=int(b.get('sample_bits',30)))
    return ResponseOptimizedSOS(inner)

def build_state(anchor,*,R=None,g=None,rbar=None,xi=None,L=None,
                transport='physical',source_transport='sqrt_radius'):
    """Make a warm start; transport is a declared proposal, never a fit.

    physical: retain dimensional tensor parameters. free_zero: adjust bare
    alpha0 to scale the absorbed Gaussian zero-mode width as 1/R. The latter
    is a free-field warm-start heuristic, not an assumption about Ising Delta.
    Source frequency scaling preserves omega*sqrt(R) only between radii;
    subsequent optimization always keeps the resulting physical omega fixed.
    """
    record=anchor['model'];oldR=float(record['physical']['R']);R=oldR if R is None else float(R)
    g=float(record['physical']['g']) if g is None else float(g)
    previous=anchor.get('physical_parameters',{})
    rbar=previous.get('rbar',DEFAULT_RBAR) if rbar is None else float(rbar)
    xi=previous.get('xi',DEFAULT_XI) if xi is None else float(xi)
    L=int(record['L']) if L is None else int(L)
    p=physical(R,g,rbar,xi);theta=np.asarray(anchor['theta'],float).copy()
    if len(theta)==11:
        theta=np.r_[theta,np.log([s for _,s in record['response_filters']]),np.log(record['beta'])]
    m=model_for(record,p,L);m.freeze_parameters(theta)
    if transport=='free_zero':
        old,_=from_record(record);old.freeze_parameters(anchor['theta'])
        target=float(old.gaussian(anchor['theta'][0])['alpha'][0])*oldR/R
        a=m.gaussian(theta[0]);offset=float(a['alpha'][0])-float(np.exp(theta[0]))
        bare=target-offset
        if not 0<bare<LAMBDA:raise ValueError('Free-zero transport has no positive absorbed Gaussian representation')
        theta[0]=np.log(bare);m.freeze_parameters(theta)
    elif transport!='physical':raise ValueError('Unknown transport')
    omega=np.asarray(anchor['omega'],float).copy()
    if source_transport=='sqrt_radius':omega*=np.sqrt(oldR/R)
    elif source_transport!='physical':raise ValueError('Unknown frequency transport')
    state=dict(model=m.parameter_metadata(theta),theta=theta,coefficients=anchor['coefficients'],omega=omega,
      Hamiltonian=hamiltonian_signature(m),physical_parameters=dict(R=R,g=g,rbar=float(rbar),xi=float(xi),
        effective_mass=float(rbar)+float(xi)/R**2,actual_normal_ordered_mass=p.r,Lambda=LAMBDA,mu=MU),
      transport=dict(tensor=transport,source=source_transport,reference_R=oldR,
        no_CFT_data_used=True,role='Warm start only; requires energy optimization and independent validation'),
      physical_projection=False,auxiliary_L=L,R5_used=False)
    return normalize(state)

def set_theta(state,theta,coefficients=None):
    m,_=from_record(state['model']);theta=np.asarray(theta,float)
    out=dict(state,theta=theta,model=m.parameter_metadata(theta))
    if coefficients is not None:out['coefficients']=np.asarray(coefficients,float)
    return normalize(out)

def reduced_state(state,x):
    """Three actual tensor coordinates: log alpha0, log rho, common quartic.
    x[2] rescales B by exp(x[2]/2), so positivity is preserved. Source c is
    optimized by the complete Rayleigh quotient at each training point.
    """
    x=np.asarray(x,float);theta=np.asarray(state['theta'],float).copy()
    if x.shape!=(3,):raise ValueError('Three reduced coordinates required')
    theta[0]+=x[0];theta[1]+=x[1];theta[2:8]*=np.exp(x[2]/2)
    return set_theta(state,theta)

class CriticalEvaluator(GaussianControlEvaluator):
    """Add exact conditional shell powers and normal4 to the frozen engine."""
    def __init__(self,*args,shell_max=4,**kwargs):
        self.shell_max=int(shell_max);super().__init__(*args,**kwargs)
    def _prepare(self):
        super()._prepare()
        if self.shell_max>self.m.L:raise ValueError('Requested shell exceeds interacting auxiliary cutoff')
        self.names+=['power_l'+str(l) for l in range(self.shell_max+1)]+['normal4']
    def _nonzero(self,z):
        T=np.einsum('nij,bjn->bin',self.a['chol'],z[:,0])
        mu=np.sum(self.m.gamma*T,axis=1)/(np.sqrt(2)*self.a['B'])
        mu[:,0]=0.
        f=(mu*self.m.F)@self.m.Y
        f2=f*f
        return mu,f2@self.m.w,(f2*f)@self.m.w,(f2*f2)@self.m.w
    def _augment(self,rows,z,x1):
        m=self.m;nr=rows[:,0];x2=rows[:,2];x4=rows[:,3]
        mu,f2,f3,f4=self._nonzero(z)
        powers=[x2]
        for l in range(1,self.shell_max+1):
            ids=m.ell==l
            conditional=np.sum(mu[:,ids]**2,axis=1)+np.sum(1/(2*self.a['B'][ids]))
            powers.append(conditional[:,None,None]*nr)
        c=self.a['cs']-self.var/m.area
        normal4=(f4+6*c*f2+3*m.area*c*c)[:,None,None]*nr
        normal4+=(4*f3/np.sqrt(m.area))[:,None,None]*x1
        normal4+=(6*f2/m.area+6*c)[:,None,None]*x2+x4/m.area
        return np.concatenate([rows,np.stack(powers+[normal4],axis=1)],axis=1)
    def _batch(self,z,coefficients=None,row_matrices=False):
        result=super()._batch(z,coefficients,row_matrices=True)
        on=self._last_polynomial_values.reshape(7,len(z),-1)
        S=on[0]@self.interp[4].T
        W=np.exp(-S+np.log(self.w)[None,:]-result['shift'])
        x1=np.einsum('bu,uij->bij',W,self.cm['powers'][1],optimize=True)
        rows=self._augment(result['rows'],z,x1);result['matrices']=rows.sum(axis=0)
        if row_matrices:result['rows']=rows
        else:result.pop('rows')
        return result
    def evaluate(self,z,*,coefficients=None,row_matrices=False):
        return super().evaluate(z,coefficients=coefficients,row_matrices=row_matrices)
    def direct_rows(self,z):
        result=super().direct_rows(z)
        x0=result['physical_x_mean'];x1=cosine_matrices(x0,self.var,self.omega)['powers'][1]
        result['matrices']=self._augment(result['matrices'],z,x1)
        return result

def evaluator(state,*,order=192,angles=(np.pi/3,np.pi),shell_max=4):
    m,_=from_record(state['model'])
    return CriticalEvaluator(m,state['theta'],state['omega'],order=order,angles=angles,shell_max=shell_max)

def observables(result,c,R,Lambda=LAMBDA):
    """Ratios use raw conditional expectations; assess denominator SNR outside."""
    v=predict(result,c);power=np.array([v['power_l'+str(l)] for l in range(5)])
    l=np.arange(5);A=1+l*(l+1)/(R*R*Lambda*Lambda)
    S=power/((2*l+1)*np.sqrt(A));D=S[:-1]-S[1:]
    return dict(energy=v['energy'],phi00_second=v['phi00_second'],phi00_fourth=v['phi00_fourth'],
      Binder=v['binder'],normal2=v['normal2'],normal4=v['normal4'],
      power=power,S=S,D=D,X=D[1]/D[0],Z=D[2]/D[1],W=D[3]/D[2],
      odd_contrast=v.get('odd_first_minus_last'),denominator_guard_required=True)

def retarget_matrices(result,physical_old,physical_new):
    """Exact fixed-state affine H change, never a ground-state mass response."""
    if any(float(physical_old[k])!=float(physical_new[k]) for k in ['R','Lam','mu']):
        raise ValueError('Affine retargeting requires identical R, Lambda, mu')
    out=dict(result);m=np.asarray(result['matrices']).copy();names=result['matrix_names']
    m[1]+=.5*(physical_new['r']-physical_old['r'])*m[names.index('normal2')]
    m[1]+=(physical_new['g']-physical_old['g'])/24*m[names.index('normal4')]
    out['matrices']=m
    out['Hamiltonian']=dict(result['Hamiltonian'],physical=dict(physical_new))
    out['fixed_state_H_affine_retarget']=True
    out['state_observables_unchanged_before_reoptimization']=True
    # An energy control fitted/computed at the old Hamiltonian cannot be
    # silently reused. Source overlap diagnostics remain valid only for the
    # original coefficients supplied to the evaluator.
    for key in ('gaussian_control','known_gaussian_control','gaussian_control_mean',
                'gaussian_control_error','control_proposal'):
        out.pop(key,None)
    out['Gaussian_energy_controls_invalidated_by_H_retarget']=True
    return out

def compact(result):return {k:v for k,v in result.items() if k not in ['row_matrices','gaussian_control']}

def source_dependencies():
    files=[Path(__file__),BASE/'engine/source_matrix.py',BASE/'engine/gaussian_control.py',BASE/'source_jobs.py']
    files+=sorted((BASE/'vendor').glob('*.py'))
    return {str(p.relative_to(HERE.parent)):sha(p) for p in files}
