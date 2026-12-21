"""Fixed-H coherent-source cPEPS matrices, with exact physical Gaussian moments.

The physical wavefunction is Psi_base(theta) sum_j c_j cos(omega_j phi00).
omega is in fixed physical coordinates; it is never changed by theta updates.
One auxiliary Gaussian direction is integrated by Gauss-Hermite quadrature;
all remaining coordinates use the inherited independent scrambled Sobol rule.
The complete quartic exponential is kept. No CFT observable enters this module.

The zero-mode physical Gaussian integral is analytic, unlike the old GH16
source-factor integral. The auxiliary action/energy are exact degree 4/6
polynomials in the integrated auxiliary direction and use seven-point
Chebyshev reconstruction. Quadrature order is a separate numerical control.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
from scipy.special import roots_hermitenorm, eval_legendre, logsumexp
from scipy.linalg import eigh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor'))
from sphere_vmc import harmonics
from optimizer_rb import zero_mode_direction
from optimizer_validation import physical_signature


def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,default=jsonable,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def _core(model,theta):
    model.freeze_parameters(theta)
    if hasattr(model,'inner'):
        return model.inner,np.asarray(model.split(theta)[0],float)
    return model,np.asarray(theta,float)


def hamiltonian_signature(model):
    signature=physical_signature(model)
    core=model.inner if hasattr(model,'inner') else model
    # The historical Projected class keeps physical_projection=False while
    # its separate K attribute explicitly restores the H0 complement.
    legacy_K=getattr(core,'K',None)
    if legacy_K is not None:
        signature=dict(signature,physical_projection=True,physical_cutoff_L=int(legacy_K))
    return signature


def cosine_matrices(mean,variance,omega):
    """Return E[p_i p_j X^n], n=0..4, plus kinetic and cross matrices.

    kinetic = E[p'_i p'_j]/2;
    cross = -E[p_i p'_j+p'_i p_j]/4.
    The latter multiplies h0+h0' in the inherited physical insertion.
    """
    mean=np.atleast_1d(np.asarray(mean,float));omega=np.asarray(omega,float)
    if variance<0 or omega.ndim!=1 or not np.all(np.isfinite(omega)):
        raise ValueError('Invalid physical Gaussian/source parameters')
    diff=omega[:,None]-omega[None,:];plus=omega[:,None]+omega[None,:]
    def moments(k):
        z=mean[:,None,None]+1j*variance*k
        cf=np.exp(1j*mean[:,None,None]*k-.5*variance*k*k)
        return np.array([cf,z*cf,(z*z+variance)*cf,
            (z**3+3*variance*z)*cf,
            (z**4+6*variance*z*z+3*variance**2)*cf])
    minus,add=moments(diff),moments(plus)
    powers=.5*(minus.real+add.real)
    kinetic=.25*omega[:,None]*omega[None,:]*(minus[0].real-add[0].real)
    cross=.125*(diff*minus[0].imag+plus*add[0].imag)
    return {'powers':powers,'kinetic':kinetic,'cross':cross}


class SourceMatrixEvaluator:
    def __init__(self,model,theta,omega,*,order=192,angles=None,batch=64):
        self.model=model;self.theta=np.asarray(theta,float).copy()
        self.omega=np.asarray(omega,float).copy()
        if len(self.omega)<1 or self.omega[0]!=0 or len(set(self.omega))!=len(self.omega):
            raise ValueError('Distinct source frequencies with constant sector first required')
        self.order=int(order);self.batch=int(batch)
        if self.order<8:raise ValueError('Auxiliary quadrature order is too low')
        self.angles=None if angles is None else np.asarray(angles,float)
        self.signature=hamiltonian_signature(model)
        self._prepare()

    def _prepare(self):
        m,t=_core(self.model,self.theta)
        if m.channels!=2 or len(t)!=11:
            raise ValueError('Requires a two-field absorbed SOS core with 11 base parameters')
        self.m,self.t=m,t
        self.a=m.gaussian(t[0])
        a=self.a
        self.var=1/(2*a['B'][0])
        self.scale=np.sqrt(1/(2*a['alpha'][0]))
        self.sig=np.sqrt(max(self.scale**2-self.var,0.))
        self.axis=zero_mode_direction(self.model,self.theta)
        self.u,self.w=roots_hermitenorm(self.order);self.w/=np.sqrt(2*np.pi)
        self.nodes=3*np.cos(np.pi*(np.arange(7)+.5)/7)
        self.interp={degree:np.polynomial.chebyshev.chebvander(self.u/3,degree) @
            np.linalg.pinv(np.polynomial.chebyshev.chebvander(self.nodes/3,degree))
            for degree in (3,4,6)}
        self.cm=cosine_matrices(self.sig*self.u,self.var,self.omega)
        self.names=['overlap','energy','phi00_second','phi00_fourth','normal2']
        if self.angles is not None:
            self.Y2,self.ell2,self.w2=harmonics(2*m.L,m.p.R,m.L)
            if not np.allclose(self.Y2[:m.n],m.Y,rtol=1e-12,atol=1e-13):
                raise AssertionError('Angular quadrature grid mismatch')
            self.Yw2=self.Y2*self.w2
            leg=eval_legendre(m.lt[None,:],np.cos(self.angles)[:,None])
            self.leg=leg[:,self.ell2].T/m.area
            cov=m.deg*m.Ft**2/(2*a['at']*m.area)
            cov[:m.L+1]=m.deg[:m.L+1]*m.Ft[:m.L+1]**2/(2*a['B'][np.arange(m.L+1)**2]*m.area)
            cov[0]=0.
            self.tail=leg@cov
            self.names+=['mean_square']
            self.names += ['odd_'+format(float(x),'.16g') for x in self.angles]
            self.names += ['even_unconnected_'+format(float(x),'.16g') for x in self.angles]
        self.coefficients=m.action_coefficients(t).copy()
        self.coefficients[m.ndirections:]=0.

    def expanded(self,z,nodes=None):
        nodes=self.nodes if nodes is None else np.asarray(nodes,float)
        out=np.repeat(np.asarray(z)[:,None],len(nodes),axis=1)
        orth=np.array([-self.axis[1],self.axis[0]])
        out[:,:,0,:,0]=nodes[None,:,None]*self.axis + z[:,0,1,0][:,None,None]*orth
        return out.reshape(-1,*z.shape[1:])

    def values(self,z):
        """Polynomial energy coefficients before physical phi00 integration."""
        m,a,coeff=self.m,self.a,self.coefficients
        T=np.einsum('nij,bjn->bin',a['chol'],z[:,0])
        D=np.einsum('nij,bjn->bin',a['minus_chol'],z[:,1])
        sf,hf,hpf=m._features((T+D)/np.sqrt(2),(T-D)/np.sqrt(2),
            physical_responses=a['physical_responses'])
        S=sf@coeff
        h=np.einsum('ban,a->bn',hf,coeff);hp=np.einsum('ban,a->bn',hpf,coeff)
        mu=np.sum(m.gamma*T,axis=1)/(np.sqrt(2)*a['B'])
        x0=mu[:,0].copy();mu[:,0]=0.
        f=(mu*m.F)@m.Y
        f2=f*f;f2i=f2@m.w;f3i=(f*f2)@m.w;f4i=(f2*f2)@m.w
        c=a['cs']-self.var/m.area
        constant=a['eg']+.5*np.sum(a['D']*(mu*mu-a['P']/(2*a['alpha']*a['B'])),axis=1)-.5*a['D'][0]*self.var
        constant+=m.p.r/2*(f2i+m.area*c)+m.p.g/24*(f4i+6*c*f2i+3*m.area*c*c)
        constant+=.5*np.sum(m.A*h*hp,axis=1)
        linear=m.p.g*f3i/(6*np.sqrt(m.area))
        quadratic=.5*(m.p.r+a['D'][0])+m.p.g/4*(f2i/m.area+c)
        return np.array([S,constant,h[:,0]+hp[:,0],linear,quadratic,x0,f2i])

    def _batch(self,z,coefficients=None,row_matrices=False):
        m=self.m
        on=self.values(self.expanded(z)).reshape(7,len(z),-1)
        S,E,H=[v@self.interp[d].T for v,d in zip(on[:3],[4,6,3])]
        logweight=-S+np.log(self.w)[None,:]
        shift=float(np.max(logweight));W=np.exp(logweight-shift)
        # linear, quadratic and nonzero-mode square are independent of u.
        l,q,v2=on[3,:,3],on[4,:,3],on[6,:,3]
        P=self.cm['powers'];N,X,X2,X3,X4=P
        kin,cross=self.cm['kinetic'],self.cm['cross']
        def mul(w,M):return np.einsum('bu,uij->bij',w,M,optimize=True)
        nr=mul(W,N)
        hr=mul(W*E,N)+mul(W,kin)+mul(W*H,cross)+l[:,None,None]*mul(W,X)+q[:,None,None]*mul(W,X2)+m.p.g/(24*m.area)*mul(W,X4)
        x2r=mul(W,X2);x4r=mul(W,X4)
        q2r=(v2+m.area*self.a['cs']-self.var)[:,None,None]*nr+x2r
        rows=[nr,hr,x2r,x4r,q2r]
        if self.angles is not None:
            T=np.einsum('nij,bjn->bin',self.a['chol'],z[:,0])
            mu=np.sum(m.gamma*T,axis=1)/(np.sqrt(2)*self.a['B'])*m.F
            mu[:,0]=0.
            square=(mu@m.Y)**2@self.Yw2.T
            V=mu**2@self.leg[:m.n]
            BB=square**2@self.leg
            C=(mu*square[:,:m.n])@self.leg[:m.n]
            v0=(mu*mu).sum(axis=1)/m.area
            mean=v0[:,None,None]*nr+x2r/m.area
            rows.append(mean)
            gs=[];evens=[];x1r=mul(W,X)
            for i,K in enumerate(self.tail):
                gg=V[:,i,None,None]*nr+x2r/m.area
                bb=BB[:,i,None,None]*nr+4*C[:,i,None,None]*x1r/np.sqrt(m.area)
                bb+=(2*v0+4*V[:,i])[:,None,None]*x2r/m.area+x4r/m.area**2
                gs.append(gg+K*nr)
                evens.append(bb+4*K*gg+2*K*K*nr)
            rows+=gs+evens
        rows=np.stack(rows,axis=1)
        # Normalization/overlap diagnostics are for the actual source state
        # when coefficients are supplied, otherwise for the base state.
        c=np.r_[1.,np.zeros(len(self.omega)-1)] if coefficients is None else np.asarray(coefficients,float)
        source_norm=np.einsum('i,bij,j->b',c,nr,c)
        if np.min(source_norm)<-1e-11*max(1.,np.max(abs(source_norm))):
            raise FloatingPointError('Negative source norm from conditional integral')
        source_norm=np.maximum(source_norm,0.)
        base_norm=nr[:,0,0]
        boundary_fraction=np.sum(W[:,:4])+np.sum(W[:,-4:])
        result=dict(matrices=rows.sum(axis=0),shift=shift,
            source_norm=source_norm,base_norm=base_norm,
            action_min=float(S.min()),action_max=float(S.max()),
            weighted_boundary_numerator=float(boundary_fraction),weight_total=float(W.sum()))
        if row_matrices:result['rows']=rows
        return result

    def direct_rows(self,z):
        """Conditional physical-x matrices at ordinary auxiliary coordinates.

        There is NO exp(-S) in these rows. Sample the inherited base auxiliary
        target exp(-z^2/2-S) with HMC, then form means of these matrices. A
        frozen source state uses the ratio c^T mean(H)c / c^T mean(N)c.
        Source norms are nonnegative reweighting factors; their ESS and HMC
        mixing must both be checked. This is not a composite-target sampler.
        """
        self._prepare()
        if hamiltonian_signature(self.model)!=self.signature:raise RuntimeError('Hamiltonian changed')
        z=np.asarray(z,float);v=self.values(z)
        S,E,H,l,q,x0,v2=v
        m=self.m;cm=cosine_matrices(x0,self.var,self.omega)
        N,X,X2,X3,X4=cm['powers']
        energy=E[:,None,None]*N+cm['kinetic']+H[:,None,None]*cm['cross']
        energy+=l[:,None,None]*X+q[:,None,None]*X2+m.p.g/(24*m.area)*X4
        q2=(v2+m.area*self.a['cs']-self.var)[:,None,None]*N+X2
        rows=[N,energy,X2,X4,q2]
        if self.angles is not None:
            T=np.einsum('nij,bjn->bin',self.a['chol'],z[:,0])
            mu=np.sum(m.gamma*T,axis=1)/(np.sqrt(2)*self.a['B'])*m.F
            mu[:,0]=0.
            square=(mu@m.Y)**2@self.Yw2.T
            V=mu**2@self.leg[:m.n];BB=square**2@self.leg
            C=(mu*square[:,:m.n])@self.leg[:m.n];v0=(mu*mu).sum(axis=1)/m.area
            rows.append(v0[:,None,None]*N+X2/m.area)
            gs=[];evens=[]
            for i,K in enumerate(self.tail):
                gg=V[:,i,None,None]*N+X2/m.area
                bb=BB[:,i,None,None]*N+4*C[:,i,None,None]*X/np.sqrt(m.area)
                bb+=(2*v0+4*V[:,i])[:,None,None]*X2/m.area+X4/m.area**2
                gs.append(gg+K*N);evens.append(bb+4*K*gg+2*K*K*N)
            rows+=gs+evens
        return dict(matrix_names=self.names,matrices=np.stack(rows,axis=1),action=S,
            physical_x_mean=x0,physical_x_variance=self.var,exponential_action_included=False,
            target='base auxiliary HMC with source-norm ratio reweighting')

    def evaluate(self,z,*,coefficients=None,row_matrices=False):
        """Matrices are divided by the estimated base norm, common to all entries.

        log_base_norm preserves the integral's scale for unbiased replicate
        pooling via pool(). Ratios and matrix tangent formulas are invariant
        to this common normalization. Seed/sample metadata are added by sample().
        """
        tick=time.perf_counter();self._prepare()
        if hamiltonian_signature(self.model)!=self.signature:raise RuntimeError('Hamiltonian changed')
        z=np.asarray(z,float)
        if z.ndim!=4 or z.shape[1:3]!=(2,2) or z.shape[3]!=self.m.n:
            raise ValueError('Wrong auxiliary sample shape')
        sums=None;shift=-np.inf;sr=[];br=[];rowparts=[]
        boundary=0.;wt=0.;amin=np.inf;amax=-np.inf
        for i in range(0,len(z),self.batch):
            b=self._batch(z[i:i+self.batch],coefficients,row_matrices)
            ns=max(shift,b['shift'])
            if sums is None:sums=np.zeros_like(b['matrices'])
            oldscale=np.exp(shift-ns);newscale=np.exp(b['shift']-ns)
            sums=sums*oldscale+b['matrices']*newscale
            boundary=boundary*oldscale+b['weighted_boundary_numerator']*newscale
            wt=wt*oldscale+b['weight_total']*newscale
            sr.append((b['source_norm'],b['shift']));br.append((b['base_norm'],b['shift']))
            if row_matrices:rowparts.append((b['rows'],b['shift']))
            shift=ns;amin=min(amin,b['action_min']);amax=max(amax,b['action_max'])
        norm=float(sums[0,0,0])
        if not np.isfinite(norm) or norm<=0:raise FloatingPointError('Invalid overlap integral')
        mats=sums/norm
        sw=np.concatenate([v*np.exp(s-shift) for v,s in sr]);bw=np.concatenate([v*np.exp(s-shift) for v,s in br])
        def diagnostic(w):
            p=w/w.sum();n=len(p);top=max(1,int(np.ceil(.01*n)))
            return dict(ess_fraction=float(1/(n*(p@p))),maximum_normalized_weight=float(p.max()),
                top_one_percent_weight_mass=float(np.sort(p)[-top:].sum()))
        out=dict(matrix_names=self.names,matrices=mats,
            log_base_norm=float(np.log(norm/len(z))+shift),
            source_diagnostics=diagnostic(sw),base_diagnostics=diagnostic(bw),
            quadrature_boundary_weight_fraction=float(boundary/wt),
            action_range=[amin,amax],samples=len(z),order=self.order,
            omega=self.omega,physical_zero_conditional_variance=self.var,
            physical_zero_gaussian_variance=self.scale**2,
            Hamiltonian=self.signature,theta=self.theta,wall_seconds=time.perf_counter()-tick,
            basis_frequencies_are_physical_and_fixed=True,physical_gaussian_source_integral='analytic')
        if row_matrices:
            out['row_matrices']=np.concatenate([r*np.exp(s-shift) for r,s in rowparts])/(norm/len(z))
        return out

    def sample(self,power,seed,**kwargs):
        z=self.model.samples(int(power),int(seed))
        out=self.evaluate(z,**kwargs)
        out.update(power=int(power),seed=int(seed),rng_rule='inherited scrambled Sobol; seed and power fully reconstruct coordinates',
            sample_digest_sha256=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest())
        return out


def pool(results):
    if not results:raise ValueError('No matrices to pool')
    names=results[0]['matrix_names']
    if any(r['matrix_names']!=names for r in results):raise ValueError('Matrix sets differ')
    for key in ('theta','omega','Hamiltonian'):
        if key in results[0]:
            reference=json.dumps(results[0][key],default=jsonable,sort_keys=True)
            if any(json.dumps(r.get(key),default=jsonable,sort_keys=True)!=reference for r in results):
                raise ValueError('Cannot pool different states/Hamiltonians: '+key)
    logs=np.array([r['log_base_norm'] for r in results]);weights=np.exp(logs-logsumexp(logs))
    return dict(matrix_names=names,matrices=np.einsum('b,bkij->kij',weights,np.array([r['matrices'] for r in results])),
        log_base_norm=float(logsumexp(logs)-np.log(len(results))),pool_weights=weights,
        replicates=len(results))


def solve(result,*,overlap_relative_cut=1e-10):
    matrices=np.asarray(result['matrices']);S=(matrices[0]+matrices[0].T)/2;H=(matrices[1]+matrices[1].T)/2
    w,V=eigh(S)
    if w[0]<-1e-10*max(1.,w[-1]):raise ValueError('Negative overlap mode')
    keep=w>overlap_relative_cut*w[-1]
    if not keep.any():raise ValueError('No resolved overlap subspace')
    transform=V[:,keep]/np.sqrt(w[keep])
    energies,v=eigh(transform.T@H@transform)
    c=transform@v[:,0]
    if c[0]<0:c=-c
    c=c/np.max(abs(c))
    return dict(coefficients=c,energy=float(energies[0]),overlap_eigenvalues=w,
        retained_overlap_rank=int(keep.sum()),overlap_condition=float(w[-1]/w[keep][0]),
        overlap_relative_cut=overlap_relative_cut,
        residual_norm=float(np.linalg.norm(H@c-energies[0]*S@c)))


def predict(result,coefficients):
    c=np.asarray(coefficients,float);a=np.einsum('i,kij,j->k',c,np.asarray(result['matrices']),c)
    vals={name:float(v/a[0]) for name,v in zip(result['matrix_names'],a)}
    vals['binder']=1-vals['phi00_fourth']/(3*vals['phi00_second']**2)
    if 'mean_square' in vals:
        mean=vals['mean_square']
        for name in result['matrix_names']:
            if name.startswith('even_unconnected_'):
                vals[name.replace('even_unconnected_','even_connected_')]=vals[name]-mean*mean
        odds=[name for name in result['matrix_names'] if name.startswith('odd_')]
        if len(odds)>=2:vals['odd_first_minus_last']=vals[odds[0]]-vals[odds[-1]]
    return vals


def tangent(model,theta,omega,z,direction,*,step=1e-4,order=192,coefficients=None,batch=64):
    theta=np.asarray(theta,float);direction=np.asarray(direction,float)
    plus=SourceMatrixEvaluator(model,theta+step*direction,omega,order=order,batch=batch).evaluate(z)
    minus=SourceMatrixEvaluator(model,theta-step*direction,omega,order=order,batch=batch).evaluate(z)
    derivative=(plus['matrices']-minus['matrices'])/(2*step)
    out=dict(step=step,direction=direction,matrix_tangent=derivative,
        minimized_energy_finite_difference=(solve(plus)['energy']-solve(minus)['energy'])/(2*step),
        plus=plus,minus=minus)
    if coefficients is not None:
        center=SourceMatrixEvaluator(model,theta,omega,order=order,batch=batch).evaluate(z)
        c=np.asarray(coefficients);energy=predict(center,c)['energy'];denom=c@center['matrices'][0]@c
        out['stationary_c_matrix_derivative']=float(c@(derivative[1]-energy*derivative[0])@c/denom)
    model.freeze_parameters(theta)
    return out


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_sample(evaluator,power,seed,path,*,coefficients=None):
    """Reuse exactly matching completed samples; atomic JSON with sample digest."""
    path=Path(path)
    identity=dict(source_sha256=file_sha(__file__),theta=evaluator.theta.tolist(),omega=evaluator.omega.tolist(),
        power=int(power),seed=int(seed),order=evaluator.order,angles=None if evaluator.angles is None else evaluator.angles.tolist(),
        Hamiltonian=evaluator.signature,coefficients=None if coefficients is None else np.asarray(coefficients).tolist())
    if path.exists():
        d=json.loads(path.read_text())
        if d['identity']!=identity:raise ValueError('Saved matrix identity mismatch')
        d['result']['matrices']=np.asarray(d['result']['matrices'])
        return d['result']
    result=evaluator.sample(power,seed,coefficients=coefficients)
    atomic_json(path,dict(status='complete',identity=identity,result=result))
    return result
