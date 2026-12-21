"""Cross-tensor RB contractions on a frozen base-HMC proposal.

Only the six real entries of the positive quartic factor B may change.  All
Gaussian geometry, normal ordering, response filters, source frequencies and
the physical Hamiltonian are frozen.  Hence every target uses the SAME
integrated auxiliary axis and retained coordinates.  For each old HMC row r,

    A_theta(r) = int du phi(u) exp[-S_theta(u,r)] O_theta(u,r) / Q_0(r),
    Q_0(r)    = int du phi(u) exp[-S_0(u,r)].

Mean(A_theta) under the old marginal gives target unnormalised matrices up to
one common old partition function.  Dividing each target row by Q_theta is
WRONG and is deliberately not offered here.  The actual source overlap
c.T N_theta c / Q_0 supplies source/importance diagnostics.

Spatial contractions are cached once as exact degree 4/6/3 Chebyshev
polynomials in u.  Further quartic trials need no harmonic contractions.
No Gaussian control variate or CFT observable enters the energy objective.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys,time
import numpy as np
from scipy.special import roots_hermitenorm,logsumexp

HERE=Path(__file__).resolve().parent
CRITICAL=HERE.parents[1]
sys.path.insert(0,str(CRITICAL))
from engine_core import evaluator,normalize,digest,solve
from source_matrix import cosine_matrices

FEATURE_VERSION='fixed_geometry_quartic_cross_RB_v1'
MATRIX_NAMES=['overlap','energy','phi00_second','phi00_fourth','normal2',
              'power_l0','power_l1','power_l2','power_l3','power_l4','normal4']


def _rotated(raw,axis):
    z=np.asarray(raw,float).copy()
    z[:,0,1,0]=z[:,0,:,0]@np.array([-axis[1],axis[0]])
    z[:,0,0,0]=0.
    return z


def _cheb(values,nodes,degree):
    inverse=np.linalg.pinv(np.polynomial.chebyshev.chebvander(nodes/3,degree))
    return np.einsum('du,bu...->bd...',inverse,values,optimize=True)


def build_features(state,raw_z,*,batch=16):
    """Cache geometry for ordinary saved HMC coordinates, preserving row order.

    The caller owns chronology and hash binding.  This never samples, fits,
    retargets H, or chooses an optimization point.
    """
    start=time.process_time();ev=evaluator(state,order=32,angles=None)
    m,a=ev.m,ev.a;raw=np.asarray(raw_z,float)
    if raw.ndim!=4 or raw.shape[1:]!=(2,2,m.n):raise ValueError('Wrong raw HMC shape')
    if len(state['theta'])!=14 or m.ndirections!=5:raise ValueError('Expected frozen 14-coordinate binary-SOS family')
    z=_rotated(raw,ev.axis);d=5
    features={key:[] for key in ['s_cheb','q_cheb','h_cheb','constants','action','zero_proxy']}
    for startrow in range(0,len(raw),int(batch)):
        zz=z[startrow:startrow+batch];rr=raw[startrow:startrow+batch]
        expanded=ev.expanded(zz);n=len(zz)
        T=np.einsum('nij,bjn->bin',a['chol'],expanded[:,0])
        D=np.einsum('nij,bjn->bin',a['minus_chol'],expanded[:,1])
        sf,hf,hpf=m._features((T+D)/np.sqrt(2),(T-D)/np.sqrt(2),
                              physical_responses=a['physical_responses'])
        sf=sf[:,:d];hf=hf[:,:d];hpf=hpf[:,:d]
        q=.5*np.einsum('ban,n,bcn->bac',hf,m.A,hpf,optimize=True)
        q=.5*(q+q.swapaxes(-1,-2))
        sc=_cheb(sf.reshape(n,7,d),ev.nodes,4)
        qc=_cheb(q.reshape(n,7,d,d),ev.nodes,6)
        hc=_cheb((hf[:,:,0]+hpf[:,:,0]).reshape(n,7,d),ev.nodes,3)
        features['s_cheb'].append(sc);features['q_cheb'].append(qc);features['h_cheb'].append(hc)
        # These constants depend only on retained nonzero physical modes.
        T0=np.einsum('nij,bjn->bin',a['chol'],rr[:,0])
        mu=np.sum(m.gamma*T0,axis=1)/(np.sqrt(2)*a['B'])
        features['zero_proxy'].append(mu[:,0].copy());mu[:,0]=0.
        f=(mu*m.F)@m.Y;f2=f*f
        f2i=f2@m.w;f3i=(f*f2)@m.w;f4i=(f2*f2)@m.w
        cv=a['cs']-ev.var/m.area
        e0=a['eg']+.5*np.sum(a['D']*(mu*mu-a['P']/(2*a['alpha']*a['B'])),axis=1)-.5*a['D'][0]*ev.var
        e0+=m.p.r/2*(f2i+m.area*cv)+m.p.g/24*(f4i+6*cv*f2i+3*m.area*cv*cv)
        linear=m.p.g*f3i/(6*np.sqrt(m.area))
        quadratic=.5*(m.p.r+a['D'][0])+m.p.g/4*(f2i/m.area+cv)
        normal2=f2i+m.area*a['cs']-ev.var
        n40=f4i+6*cv*f2i+3*m.area*cv*cv
        n41=4*f3i/np.sqrt(m.area);n42=6*f2i/m.area+6*cv
        shell=[]
        for l in range(1,5):
            ids=m.ell==l
            shell.append(np.sum(mu[:,ids]**2,axis=1)+np.sum(1/(2*a['B'][ids])))
        features['constants'].append(np.stack([e0,linear,quadratic,normal2,n40,n41,n42,*shell],axis=1))
        rawu=rr[:,0,:,0]@ev.axis
        vb=np.polynomial.chebyshev.chebvander(rawu/3,4)
        features['action'].append(np.einsum('bd,bda,a->b',vb,sc,ev.coefficients[:5]))
    arrays={key:np.concatenate(value) for key,value in features.items()}
    meta=dict(kind=FEATURE_VERSION,state=normalize(state),state_sha256=digest(state),
        rows=len(raw),axis=ev.axis.tolist(),variance=float(ev.var),sig=float(ev.sig),
        area=float(m.area),g=float(m.p.g),actual_normal_ordered_mass=float(m.p.r),
        omega=ev.omega.tolist(),reference_kappa=ev.coefficients[:5].tolist(),
        reference_theta=ev.theta.tolist(),matrix_names=MATRIX_NAMES,
        shared_axis=True,variable_theta_indices=list(range(2,8)),
        physical_H_and_source_frequencies_fixed=True,
        gaussian_controls_used=False,cpu_seconds=time.process_time()-start)
    return arrays,meta


class QuarticRBCache:
    """Energy-only source-GEVP and optional full observer rows from a cache."""
    def __init__(self,arrays,meta,*,order=192,batch=128):
        if meta['kind']!=FEATURE_VERSION:raise ValueError('Feature version mismatch')
        self.arrays=arrays;self.meta=meta;self.order=int(order);self.batch=int(batch)
        self.u,self.w=roots_hermitenorm(self.order);self.w/=np.sqrt(2*np.pi)
        self.v={d:np.polynomial.chebyshev.chebvander(self.u/3,d) for d in [3,4,6]}
        self.cm=cosine_matrices(float(meta['sig'])*self.u,float(meta['variance']),meta['omega'])
        self.reference_theta=np.array(meta['reference_theta'])
        self.kappa0=np.array(meta['reference_kappa'])
        ev=evaluator(meta['state'],order=32,angles=None)
        self.m,self.base_t=ev.m,ev.t.copy()
        # No physical/model mutation occurs when mapping B to polynomial kappa.
        self.logq0=[]
        for offset in range(0,len(arrays['s_cheb']),self.batch):
            ss=arrays['s_cheb'][offset:offset+self.batch]
            s=np.einsum('bda,a,ud->bu',ss,self.kappa0,self.v[4],optimize=True)
            self.logq0.append(logsumexp(-s+np.log(self.w),axis=1))
        self.logq0=np.concatenate(self.logq0)

    def parameters(self,theta):
        theta=np.asarray(theta,float)
        if theta.shape!=self.reference_theta.shape:raise ValueError('Wrong theta dimension')
        fixed=np.r_[0:2,8:14]
        if not np.array_equal(theta[fixed],self.reference_theta[fixed]):
            raise ValueError('Cached cross-theta RB permits ONLY B[2:8] changes')
        t=self.base_t.copy();t[2:8]=theta[2:8]
        return self.m.action_coefficients(t)[:5],self.m.action_parameter_jacobian(t)[:5,:6]

    def _point(self,kappa,offset):
        sl=slice(offset,offset+self.batch);a=self.arrays
        sc=a['s_cheb'][sl];qc=a['q_cheb'][sl];hc=a['h_cheb'][sl]
        S=np.einsum('bda,a,ud->bu',sc,kappa,self.v[4],optimize=True)
        E=np.einsum('bdij,i,j,ud->bu',qc,kappa,kappa,self.v[6],optimize=True)
        H=np.einsum('bda,a,ud->bu',hc,kappa,self.v[3],optimize=True)
        logw=-S+np.log(self.w)-self.logq0[sl,None]
        if np.max(logw)>650:raise FloatingPointError('Cross-state conditional weights overflow; outside trust region')
        W=np.exp(logw)
        return sl,sc,qc,hc,E,H,W,a['constants'][sl]

    def evaluate(self,theta,*,coefficients=None,gradient=True,observers=False,rows=True):
        tick=time.process_time();kappa,jac=self.parameters(theta)
        N,X,X2,X3,X4=self.cm['powers'];kin=self.cm['kinetic'];cross=self.cm['cross']
        parts=[];baseweights=[];boundary=0.;total=0.
        def mul(w,M):return np.einsum('bu,uij->bij',w,M,optimize=True)
        for offset in range(0,len(self.logq0),self.batch):
            sl,sc,qc,hc,E,H,W,cst=self._point(kappa,offset)
            e0,linear,quadratic,n2,n40,n41,n42=[cst[:,j,None,None] for j in range(7)]
            nr=mul(W,N)
            hr=mul(W*E,N)+e0*nr+mul(W,kin)+mul(W*H,cross)
            hr+=linear*mul(W,X)+quadratic*mul(W,X2)+self.meta['g']/(24*self.meta['area'])*mul(W,X4)
            rr=[nr,hr]
            if observers:
                x1=mul(W,X);x2=mul(W,X2);x4=mul(W,X4)
                normal4=n40*nr+n41*x1+n42*x2+x4/self.meta['area']
                rr+=[x2,x4,n2*nr+x2,x2]
                rr+=[cst[:,j,None,None]*nr for j in range(7,11)]
                rr+=[normal4]
            parts.append(np.stack(rr,axis=1));baseweights.append(nr[:,0,0])
            boundary+=float(W[:,:4].sum()+W[:,-4:].sum());total+=float(W.sum())
        rr=np.concatenate(parts);mat=rr.mean(axis=0)
        names=MATRIX_NAMES if observers else MATRIX_NAMES[:2]
        result=dict(matrix_names=names,matrices=mat)
        solution=solve(result)
        c=np.asarray(solution['coefficients'] if coefficients is None else coefficients,float)
        contractions=np.einsum('i,bkij,j->bk',c,rr,c)
        norm=contractions[:,0];energy=float(contractions[:,1].mean()/norm.mean())
        if not np.all(np.isfinite(norm)) or np.min(norm)<-1e-10*max(1.,np.max(abs(norm))):
            raise FloatingPointError('Invalid combined source/importance norm')
        norm=np.maximum(norm,0.)
        out=dict(result,source_solution=solution,coefficients=c,energy=energy,
            norm=norm,base_norm=np.concatenate(baseweights),energy_influence=(contractions[:,1]-energy*norm)/norm.mean(),
            quadrature_boundary_fraction=boundary/total,
            cpu_seconds=time.process_time()-tick,order=self.order,
            cross_theta_estimator='Q_theta,O(r)/Q_reference,00(r)',
            source_coefficients_optimized=coefficients is None,
            source_normalization_constant=float(norm.mean()))
        if rows:out['row_matrices']=rr
        if gradient:
            nc=np.einsum('i,uij,j->u',c,N,c);xc=np.einsum('i,uij,j->u',c,X,c)
            x2c=np.einsum('i,uij,j->u',c,X2,c);x4c=np.einsum('i,uij,j->u',c,X4,c)
            kc=np.einsum('i,uij,j->u',c,kin,c);cc=np.einsum('i,uij,j->u',c,cross,c)
            gradparts=[];scoreparts=[]
            for offset in range(0,len(self.logq0),self.batch):
                sl,sc,qc,hc,E,H,W,cst=self._point(kappa,offset)
                sf=np.einsum('bda,ud->bua',sc,self.v[4],optimize=True)
                hder=np.einsum('bda,ud->bua',hc,self.v[3],optimize=True)
                eder=2*np.einsum('bdij,j,ud->bui',qc,kappa,self.v[6],optimize=True)
                local=(E+cst[:,0,None])*nc+kc+H*cc+cst[:,1,None]*xc+cst[:,2,None]*x2c+self.meta['g']/(24*self.meta['area'])*x4c
                differential=eder*nc[None,:,None]+hder*cc[None,:,None]-sf*(local-energy*nc)[:,:,None]
                gradparts.append(np.einsum('bu,bua->ba',W,differential,optimize=True)/norm.mean())
                scoreparts.append(-np.einsum('bu,u,bua->ba',W,nc,sf,optimize=True)/norm.mean())
            gi=np.concatenate(gradparts)@jac
            out['gradient_B']=gi.mean(axis=0);out['gradient_contribution_rows_B']=gi
            out['norm_derivative_rows_B']=np.concatenate(scoreparts)@jac
            out['gradient_is_source_envelope']=coefficients is None
        out['cpu_seconds']=time.process_time()-tick
        return out


def weight_diagnostics(weights,chronology_shape=None):
    w=np.asarray(weights,float)
    if np.min(w)<0 or not np.all(np.isfinite(w)) or w.sum()<=0:raise ValueError('Invalid weights')
    def one(v):
        p=v/v.sum();return dict(ESS_fraction=float(1/(len(p)*(p@p))),
            maximum_normalized_weight=float(p.max()),
            top_one_percent_weight_mass=float(np.sort(p)[-max(1,int(np.ceil(.01*len(p)))):].sum()))
    out=dict(pooled=one(w.ravel()))
    if chronology_shape is not None:
        z=w.reshape(chronology_shape)
        if z.ndim!=2:raise ValueError('Chronology must be [time,chain]')
        out['per_chain']=[one(z[:,j]) for j in range(z.shape[1])]
    return out
