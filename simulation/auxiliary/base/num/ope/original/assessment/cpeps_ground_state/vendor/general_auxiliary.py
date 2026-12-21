"""General interacting auxiliary potentials for a compensated sphere cPEPS.

The physical Hamiltonian and its normal ordering are fixed.  The auxiliary
potential is evaluated in full, not expanded in its couplings:

 U(x) = integral [x.T T x/(2 beta**2)
          + sum_d kappa_d :(v_d.x)**4:/(24 beta**4)].

T is an independent, signed symmetric matrix; kappa>=0.  Mixed directions
preserve the global Z2 and SO(3).  Constants in Wick polynomials are omitted
because they cancel in normalized expectations.  Full cross-field Wick
covariances are nevertheless included in every quadratic subtraction.

All Gaussian compensators are integrated analytically, as in the independently
validated previous family.  The remaining positive doubled-field integral is
contracted by scrambled quasi-Monte Carlo or by any supplied Gaussian samples.
"""
from __future__ import annotations

import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from dataclasses import asdict
import numpy as np
from scipy.special import ndtri, logsumexp
from scipy.stats import qmc

from sphere_vmc import SphereCPEPS, Physical
from family_refinement import ShapeSphereCPEPS, physical_at


def default_directions(channels, mixed=True):
    vectors = list(np.eye(channels))
    if mixed:
        for a in range(channels):
            for b in range(a + 1, channels):
                for sign in (1., -1.):
                    v = np.zeros(channels)
                    v[a], v[b] = 1 / np.sqrt(2), sign / np.sqrt(2)
                    vectors.append(v)
    return np.asarray(vectors)


class GeneralAuxSphere(ShapeSphereCPEPS):
    """Finite local polynomial auxiliary theory with independent mass/quartics.

    Parameters are [log_alpha_zero, log_rho, kappa_d..., T_ab...].
    The coefficients kappa and T are NOT logarithmic coordinates.  Supporting
    exact zero permits exact embedding of the earlier variational manifolds.
    """
    def __init__(self, p=None, L=4, beta=4., specs=None, directions=None,
                 quadratic=True, quadratic_pairs=None, D=8, tail=2048,
                 physical_projection=False, sample_bits=30):
        if p is None:
            p = physical_at(1., L, -.35)
        if specs is None:
            specs = [('single', 4.), ('single', p.Lam**2)]
        super().__init__(p, L=L, beta=beta, s=specs[0][1], D=D, tail=tail)
        self.specs = [(str(kind), float(s)) for kind, s in specs]
        self.channels = len(self.specs)
        self.aux_poles = np.array([s for _, s in self.specs])
        self.tail = int(tail)
        self.physical_projection = bool(physical_projection)
        self.sample_bits = int(sample_bits)
        if not 1 <= self.sample_bits <= 52:
            raise ValueError('Sobol bit depth must lie between 1 and 52.')
        Js, Gs = [], []
        for kind, pole in self.specs:
            if pole <= 0:
                raise ValueError('Auxiliary poles must be positive.')
            js = 1 / (1 + self.q / pole)
            if kind == 'single':
                J, G = js, js
            elif kind == 'product':
                if abs(pole - p.Lam**2) < 1e-12:
                    raise ValueError('Local two-field product realization requires unequal poles.')
                J, G = self.F * js, (self.F + js) / 2
            else:
                raise ValueError(f'Unknown response kind {kind}')
            Js.append(J)
            Gs.append(G)
        self.Jmulti, self.Gmulti = np.array(Js), np.array(Gs)
        self.gamma = self.beta * self.Jmulti / self.Gmulti
        if directions is None:
            directions = default_directions(self.channels)
        self.directions = np.asarray(directions, dtype=float)
        if self.directions.ndim != 2 or self.directions.shape[1] != self.channels:
            raise ValueError('Each quartic direction must contain one entry per channel.')
        if np.any(np.linalg.norm(self.directions, axis=1) == 0):
            raise ValueError('Zero quartic directions are redundant.')
        self.ndirections = len(self.directions)
        if quadratic_pairs is None:
            quadratic_pairs = ([(a,b) for a in range(self.channels)
                                for b in range(a,self.channels)] if quadratic else [])
        self.quadratic_pairs = [tuple(map(int, pair)) for pair in quadratic_pairs]
        if any(not 0 <= a <= b < self.channels for a,b in self.quadratic_pairs):
            raise ValueError('Quadratic pairs must obey 0<=a<=b<channels.')
        if len(set(self.quadratic_pairs)) != len(self.quadratic_pairs):
            raise ValueError('Duplicate quadratic pair.')
        self.nquadratic = len(self.quadratic_pairs)
        self.naction = self.ndirections + self.nquadratic
        self.parameter_names = (['log_alpha_zero','log_rho']
            + [f'kappa_{i}' for i in range(self.ndirections)]
            + [f'T_{a}_{b}' for a,b in self.quadratic_pairs])
        # The physical reference alpha0 is FIXED, independent of variational alpha.
        self.Caux_matrix = (np.diag(self.Gmulti.sum(axis=1))
            + self.beta**2 * (self.Jmulti / (2*self.a_ref)) @ self.Jmulti.T) / self.area
        self.Cauxmulti = np.diag(self.Caux_matrix).copy()
        self.direction_covariances = np.einsum('da,ab,db->d',
            self.directions, self.Caux_matrix, self.directions)
        self.direction_responses = self.directions @ self.Jmulti

    def set_responses(self,specs=None,beta=None):
        """Change only trial-state auxiliary poles/source; H and H0 stay fixed."""
        if specs is None:
            specs = self.specs
        specs = [(str(kind),float(s)) for kind,s in specs]
        if len(specs) != self.channels:
            raise ValueError('Changing channel count requires a new model.')
        if beta is not None:
            if not np.isfinite(beta) or beta <= 0:
                raise ValueError('Source strength beta must be positive.')
            self.beta = float(beta)
        Js,Gs = [],[]
        for kind,pole in specs:
            if pole <= 0:
                raise ValueError('Auxiliary poles must be positive.')
            js = 1/(1+self.q/pole)
            if kind == 'single':
                J,G = js,js
            elif kind == 'product':
                if abs(pole-self.p.Lam**2)<1e-12:
                    raise ValueError('Local product realization requires unequal poles.')
                J,G = self.F*js,(self.F+js)/2
            else:
                raise ValueError(kind)
            Js.append(J);Gs.append(G)
        self.specs = specs
        self.aux_poles = np.array([s for _,s in specs])
        self.s = specs[0][1]
        self.J = 1/(1+self.q/self.s)
        self.Jmulti,self.Gmulti = np.array(Js),np.array(Gs)
        self.gamma = self.beta*self.Jmulti/self.Gmulti
        self.Caux_matrix = (np.diag(self.Gmulti.sum(axis=1))
            + self.beta**2*(self.Jmulti/(2*self.a_ref))@self.Jmulti.T)/self.area
        self.Cauxmulti = np.diag(self.Caux_matrix).copy()
        self.Caux = float(self.Cauxmulti[0])
        self.direction_covariances = np.einsum('da,ab,db->d',
            self.directions,self.Caux_matrix,self.directions)
        self.direction_responses = self.directions@self.Jmulti
        self._general_gaussian_key = None
        self._cached_key = None
        return self

    def bounds(self, quartic_max=100., mass_max=20.):
        return [(-5., np.log(self.p.Lam)-.002), (-2.,2.)] \
            + [(0.,float(quartic_max))]*self.ndirections \
            + [(-float(mass_max),float(mass_max))]*self.nquadratic

    def initial_theta(self, alpha0=None, rho=1., quartic=None, mixed_seed=0.):
        if alpha0 is None:
            alpha0 = self.p.mu
        if quartic is None:
            quartic = max(self.p.g/(2*self.channels), .01)
        kappas = np.full(self.ndirections, float(mixed_seed))
        # Default axes are first; for custom directions distribute a small stable seed.
        for a in range(self.channels):
            candidates = np.where(np.max(np.abs(self.directions - np.eye(self.channels)[a]),axis=1)<1e-12)[0]
            if len(candidates):
                kappas[candidates[0]] = quartic
        return np.r_[np.log(alpha0), np.log(rho), kappas, np.zeros(self.nquadratic)]

    def action_coefficients(self, theta):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (2+self.naction,) or not np.all(np.isfinite(theta)):
            raise ValueError(f'Expected {2+self.naction} finite parameters.')
        if np.any(theta[2:2+self.ndirections] < -1e-13):
            raise ValueError('Negative quartic direction coefficient.')
        return theta[2:]

    def quadratic_matrix(self, theta):
        coeffs = self.action_coefficients(theta)
        matrix = np.zeros((self.channels,self.channels))
        for value,(a,b) in zip(coeffs[self.ndirections:], self.quadratic_pairs):
            matrix[a,b] = matrix[b,a] = value
        return matrix

    def stability_diagnostic(self, theta):
        """A sufficient coercivity check; false is inconclusive for a Gaussian term.

        Spanning positive quartic directions imply coercivity for any finite T.
        A positive-semidefinite T is also safe with rank-deficient quartics.
        The exact Gaussian-only criterion is checked separately by gaussian_only.
        """
        coeff = self.action_coefficients(theta)
        kappas = coeff[:self.ndirections]
        gram = (self.directions.T * kappas) @ self.directions
        rank_eigs = np.linalg.eigvalsh(gram)
        T_eigs = np.linalg.eigvalsh(self.quadratic_matrix(theta))
        full_span = rank_eigs[0] > 1e-12*max(1.,rank_eigs[-1])
        safe = bool(full_span or T_eigs[0] >= -1e-12)
        return dict(sufficient_stability=safe, quartic_spans_fields=bool(full_span),
                    quartic_direction_gram_eigenvalues=rank_eigs.tolist(),
                    auxiliary_quadratic_eigenvalues=T_eigs.tolist())

    def freeze_parameters(self, theta):
        self.action_coefficients(theta)
        self._logrho = float(theta[1])
        self.frozen_theta = np.asarray(theta,dtype=float).copy()
        return self

    def gaussian(self, log_alpha_zero):
        key = (float(log_alpha_zero),float(self._logrho))
        if getattr(self,'_general_gaussian_key',None) == key:
            return self._general_gaussian
        a = ShapeSphereCPEPS.gaussian(self,log_alpha_zero).copy()
        if self.physical_projection:
            a['at'] = a['at'].copy()
            a['at'][self.lt>self.L] = self.art[self.lt>self.L]
            delta = a['at']-self.art
            a['eg'] = float(np.sum(self.deg*self.At*delta**2/(4*a['at'])))
            a['dc'] = float(np.sum(self.deg*self.Ft**2*(-delta)
                                  /(2*a['at']*self.art))/self.area)
        P = self.beta**2 * np.sum(self.Jmulti**2/self.Gmulti,axis=0)
        B = a['alpha'] + P
        a.update(P=P,B=B,cs=a['dc']-np.sum(self.F**2*P/(2*a['alpha']*B))/self.area)
        J,G = self.Jmulti.T,self.Gmulti.T
        ct = self.beta**2*J[:,:,None]*J[:,None,:]/a['alpha'][:,None,None]
        ct += np.eye(self.channels)[None,:,:]*G[:,:,None]
        a['chol'] = np.linalg.cholesky(ct)
        a['plus_covariance'] = ct
        self._general_gaussian_key, self._general_gaussian = key,a
        return a

    def samples(self,power,seed):
        uniform=qmc.Sobol(2*self.channels*self.n,scramble=True,seed=seed,
            bits=self.sample_bits).random_base2(power)
        # Scrambled digital nets can contain exactly zero. ndtri(0) is -inf.
        # Replace only endpoint cells by their midpoint; every previously valid
        # nonzero stream value stays bit-for-bit unchanged at the same bit depth.
        midpoint=np.ldexp(.5,-self.sample_bits)
        uniform[uniform==0.]=midpoint
        uniform[uniform>=1.]=1.-midpoint
        normal=ndtri(uniform)
        if not np.all(np.isfinite(normal)):
            raise FloatingPointError('Nonfinite Gaussian Sobol sample after endpoint repair.')
        return normal.reshape(-1,2,self.channels,self.n)

    def _features(self,x,xp,physical_responses=None):
        """Action and its physical logarithmic-derivative insertion per coefficient."""
        if physical_responses is None:
            physical_responses = self.beta*self.Jmulti
        N = len(x)
        S = np.empty((N,self.naction))
        H = np.empty((N,self.naction,self.n))
        Hp = np.empty_like(H)
        for d,(v,C) in enumerate(zip(self.directions,self.direction_covariances)):
            y = np.einsum('a,ban->bn',v,x) @ self.Y
            yp = np.einsum('a,ban->bn',v,xp) @ self.Y
            y2,yp2 = y*y,yp*yp
            S[:,d] = ((y2*y2+yp2*yp2-6*C*(y2+yp2))@self.w)/(24*self.beta**4)
            h = ((y*y2-3*C*y)*self.w) @ self.Y.T / (6*self.beta**4)
            hp = ((yp*yp2-3*C*yp)*self.w) @ self.Y.T / (6*self.beta**4)
            response = v@physical_responses
            H[:,d] = h*response
            Hp[:,d] = hp*response
        for k,(a,b) in enumerate(self.quadratic_pairs,self.ndirections):
            pref = .5 if a==b else 1.
            S[:,k] = pref*np.sum(x[:,a]*x[:,b]+xp[:,a]*xp[:,b],axis=1)/self.beta**2
            H[:,k] = x[:,b]*physical_responses[a]/self.beta**2
            Hp[:,k] = xp[:,b]*physical_responses[a]/self.beta**2
            if a != b:
                H[:,k] += x[:,a]*physical_responses[b]/self.beta**2
                Hp[:,k] += xp[:,a]*physical_responses[b]/self.beta**2
        return S,H,Hp

    def arrays(self,z,theta,observables=False,derivatives=False):
        self.freeze_parameters(theta)
        coeffs = self.action_coefficients(theta)
        a = self.gaussian(theta[0])
        t = np.einsum('nij,bjn->bin',a['chol'],z[:,0])
        d = z[:,1]*np.sqrt(self.Gmulti)
        x,xp = (t+d)/np.sqrt(2),(t-d)/np.sqrt(2)
        Sf,Hf,Hpf = self._features(x,xp)
        S = Sf @ coeffs
        h,hp = np.einsum('ban,a->bn',Hf,coeffs),np.einsum('ban,a->bn',Hpf,coeffs)
        m = np.sum(self.gamma*t,axis=1)/(np.sqrt(2)*a['B'])
        v = (m*self.F) @ self.Y
        v2 = v*v
        v2int,v4int = v2@self.w,(v2*v2)@self.w
        normal2 = v2int+self.area*a['cs']
        normal4 = v4int+6*a['cs']*v2int+3*self.area*a['cs']**2
        free = a['eg']+.5*np.sum(a['D']*(m*m-a['P']/(2*a['alpha']*a['B'])),axis=1)
        ebase = free+self.p.r/2*normal2+self.p.g/24*normal4
        e = ebase+.5*np.sum(self.A*h*hp,axis=1)
        known = a['eg']+self.area*(self.p.r*a['dc']/2+self.p.g*a['dc']**2/8)
        out = dict(S=S,e=e,ebase=ebase,known_energy=known,a=a)
        if derivatives:
            de = .5*np.einsum('n,ban,bn->ba',self.A,Hf,hp)
            de += .5*np.einsum('n,bn,ban->ba',self.A,h,Hpf)
            out.update(dS=Sf,de=de)
        if observables:
            var0,m0 = 1/(2*a['B'][0]),m[:,0]
            out.update(m2=m0*m0+var0,m4=m0**4+6*var0*m0*m0+3*var0**2,
                       normal2=normal2,normal4=normal4,v=v,m=m,
                       known_m2=1/(2*a['alpha'][0]),known_m4=3/(4*a['alpha'][0]**2))
        return out

    def evaluate(self,z,theta,details=False,batch=512):
        result = SphereCPEPS.evaluate(self,z,theta,details,batch)
        if details:
            for key in ['s','lam','u','Caux']:
                result.pop(key,None)
            result.update(self.parameter_metadata(theta))
        return result

    def value_and_grad(self,z,theta,batch=512,fd_step=1e-5,gaussian_fd=True):
        """Energy gradient, analytic for every local-action coefficient.

        Differentiates the same bounded influence-control coefficient as evaluate,
        including its parameter dependence away from clipping boundaries.
        The two Gaussian coordinates use centered common-sample differences.
        """
        theta = np.asarray(theta,dtype=float)
        parts = [self.arrays(z[k:k+batch],theta,derivatives=True)
                 for k in range(0,len(z),batch)]
        S,e,b,dS,de = [np.concatenate([p[key] for p in parts])
                       for key in ('S','e','ebase','dS','de')]
        prob = np.exp(-S-logsumexp(-S))
        raw = float(prob@e)
        centeredS = dS-prob@dS
        dp = -prob[:,None]*centeredS
        draw = prob@de + e@dp
        center = b-b.mean()
        variance = float(center@center)
        cv_unclipped = float((len(z)*prob*(e-raw))@center/variance) if variance>1e-30 else 0.
        cv = float(np.clip(cv_unclipped,0.,1.))
        correction = float(b.mean())-parts[0]['known_energy']
        grad_action = draw.copy()
        if 0 < cv_unclipped < 1:
            dcv = len(z)*((center*(e-raw))@dp
                         +(center*prob)@de-(center@prob)*draw)/variance
            grad_action -= dcv*correction
        value = raw-cv*correction
        gradient = np.r_[np.zeros(2),grad_action]
        ess_fraction = float(1/(len(z)*(prob@prob)))
        grad_log_ess = np.r_[np.zeros(2),
            2*((prob*prob)@dS/(prob@prob)-prob@dS)]
        if gaussian_fd:
            for j in range(2):
                plus,minus = theta.copy(),theta.copy()
                plus[j] += fd_step
                minus[j] -= fd_step
                pval = self.evaluate(z,plus,details=True,batch=batch)
                mval = self.evaluate(z,minus,details=True,batch=batch)
                gradient[j] = (pval['energy']-mval['energy'])/(2*fd_step)
                grad_log_ess[j] = (np.log(pval['ess_fraction'])
                                  -np.log(mval['ess_fraction']))/(2*fd_step)
        self.freeze_parameters(theta)
        self.gaussian(theta[0])
        self.last_objective_diagnostics = dict(ess_fraction=ess_fraction,
            grad_log_ess=grad_log_ess,energy_control_coefficient=cv,
            raw_energy=raw,normalized_weight_max=float(prob.max()))
        return float(value),gradient

    def parameter_metadata(self,theta):
        self.freeze_parameters(theta)
        a = self.gaussian(theta[0])
        coeffs = self.action_coefficients(theta)
        return dict(model_class=type(self).__name__,family='general_interacting_auxiliary',
            physical=asdict(self.p),L=int(self.L),beta=float(self.beta),channels=self.channels,
            D=len(self.poles),covariance_tail_L=self.tail,response_filters=self.specs,
            physical_projection=self.physical_projection,
            sample_bits=self.sample_bits,
            sampling_rule='Sobol endpoint-only digital-cell midpoint; nonzero interior values unchanged',
            directions=self.directions.tolist(),quadratic=bool(self.nquadratic),
            quadratic_pairs=self.quadratic_pairs,theta=theta.tolist() if isinstance(theta,np.ndarray) else list(theta),
            theta_layout=self.parameter_names,kappas=coeffs[:self.ndirections].tolist(),
            auxiliary_quadratic_matrix=self.quadratic_matrix(theta).tolist(),
            auxiliary_wick_covariance=self.Caux_matrix.tolist(),
            direction_wick_covariances=self.direction_covariances.tolist(),
            alpha0=float(a['alpha'][0]),rho=float(np.exp(theta[1])),
            transformed_poles=a['transformed_poles'].tolist(),
            alpha_by_l=[float(a['alpha'][l*l]) for l in range(self.L+1)],
            action_convention='U2=x.T T x/(2 beta^2); U4=sum kappa :(v.x)^4:/(24 beta^4)',
            stability=self.stability_diagnostic(theta))

    @classmethod
    def from_record(cls,record):
        model = cls(Physical(**record['physical']),L=record['L'],beta=record['beta'],
            specs=record['response_filters'],directions=record['directions'],
            quadratic_pairs=record.get('quadratic_pairs'),quadratic=record.get('quadratic',True),
            D=record.get('D',8),tail=record.get('covariance_tail_L',2048),
            physical_projection=record.get('physical_projection',False),
            sample_bits=record.get('sample_bits',30))
        theta = np.asarray(record['theta'],dtype=float)
        model.freeze_parameters(theta)
        return model,theta

    def embed_axis_couplings(self,gaussian_theta,axis_couplings):
        theta = np.r_[np.asarray(gaussian_theta,dtype=float),np.zeros(self.naction)]
        if len(gaussian_theta)!=2 or len(axis_couplings)!=self.channels:
            raise ValueError('Need two Gaussian coordinates and one coupling per channel.')
        for c,coupling in enumerate(axis_couplings):
            matches = np.where(np.max(abs(self.directions-np.eye(self.channels)[c]),axis=1)<1e-12)[0]
            if not len(matches) and coupling != 0:
                raise ValueError('Cannot embed a missing coordinate-axis quartic.')
            if len(matches):
                theta[2+matches[0]] = coupling
        return theta

    def embed_twochannel(self,oldtheta):
        if self.channels != 2:
            raise ValueError('embed_twochannel expects the original two response channels.')
        return self.embed_axis_couplings(oldtheta[:2],np.exp(oldtheta[2:]))

    def embed_magic(self,oldtheta,oldcoeffs):
        return self.embed_axis_couplings(oldtheta[:2],np.exp(oldtheta[2])*self.p.g*np.array(oldcoeffs))

    def action_and_grad_z(self,z,theta):
        """Non-Gaussian action and derivative in whitened doubled coordinates.

        For HMC, add .5*sum(z*z) to the action and z to this gradient.
        """
        self.freeze_parameters(theta)
        coeffs = self.action_coefficients(theta)
        a = self.gaussian(theta[0])
        t = np.einsum('nij,bjn->bin',a['chol'],z[:,0])
        d = z[:,1]*np.sqrt(self.Gmulti)
        x,xp = (t+d)/np.sqrt(2),(t-d)/np.sqrt(2)
        gx,gxp = np.zeros_like(x),np.zeros_like(xp)
        S = np.zeros(len(z))
        for k,(v,C) in enumerate(zip(self.directions,self.direction_covariances)):
            kappa = coeffs[k]
            if kappa == 0:
                continue
            y = np.einsum('a,ban->bn',v,x)@self.Y
            yp = np.einsum('a,ban->bn',v,xp)@self.Y
            y2,yp2 = y*y,yp*yp
            S += kappa*((y2*y2+yp2*yp2-6*C*(y2+yp2))@self.w)/(24*self.beta**4)
            dy = kappa*((y*y2-3*C*y)*self.w)@self.Y.T/(6*self.beta**4)
            dyp = kappa*((yp*yp2-3*C*yp)*self.w)@self.Y.T/(6*self.beta**4)
            gx += v[None,:,None]*dy[:,None,:]
            gxp += v[None,:,None]*dyp[:,None,:]
        T = self.quadratic_matrix(theta)/self.beta**2
        tx,txp = np.einsum('ac,bcn->ban',T,x),np.einsum('ac,bcn->ban',T,xp)
        S += .5*np.sum(x*tx+xp*txp,axis=(1,2))
        gx,gxp = gx+tx,gxp+txp
        gt,gd = (gx+gxp)/np.sqrt(2),(gx-gxp)/np.sqrt(2)
        gz = np.empty_like(z)
        gz[:,0] = np.einsum('nij,bin->bjn',a['chol'],gt)
        gz[:,1] = gd*np.sqrt(self.Gmulti)
        return S,gz


class SOSAuxSphere(GeneralAuxSphere):
    """General nonnegative binary quartic plus independent signed quadratic.

    P4(x)=z(x).T K z(x), z=(x1**2,x2**2,sqrt(2)*x1*x2), K=B B.T.
    B is a real lower-triangular 3x3 matrix with six independent coordinates.
    Every nonnegative homogeneous binary quartic admits an SOS Gram matrix;
    the Gram representation is redundant, but imposes no rank-one-positive
    decomposition restriction on the physical quartic polynomial.

    We evaluate the Wick polynomial by a linear decomposition into five
    independent fourth powers.  Those internal coefficients may be negative;
    the total leading polynomial remains nonnegative by construction.
    """
    SOS_DIRECTIONS = np.array([[1.,0.],[0.,1.],[1.,1.],[1.,-1.],[1.,2.]])
    FACTOR_PAIRS = [(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)]

    def __init__(self,p=None,L=4,beta=4.,specs=None,directions=None,
                 quadratic=True,quadratic_pairs=None,D=8,tail=2048,
                 physical_projection=False,sample_bits=30):
        if specs is not None and len(specs)!=2:
            raise ValueError('SOSAuxSphere currently implements two auxiliary fields.')
        if directions is not None and not np.array_equal(directions,self.SOS_DIRECTIONS):
            raise ValueError('SOS fourth-power basis is fixed by the implementation.')
        super().__init__(p,L,beta,specs,self.SOS_DIRECTIONS,quadratic,
            quadratic_pairs,D,tail,physical_projection,sample_bits)
        V = self.directions
        matrix = np.array([V[:,0]**4,4*V[:,0]**3*V[:,1],
            6*V[:,0]**2*V[:,1]**2,4*V[:,0]*V[:,1]**3,V[:,1]**4])
        self._quartic_basis_inverse = np.linalg.inv(matrix)
        self.parameter_names = ['log_alpha_zero','log_rho'] \
            + [f'B_{a}_{b}' for a,b in self.FACTOR_PAIRS] \
            + [f'T_{a}_{b}' for a,b in self.quadratic_pairs]

    @staticmethod
    def _gram_to_polynomial(K):
        return np.array([K[0,0],2*np.sqrt(2)*K[0,2],
            2*K[0,1]+2*K[2,2],2*np.sqrt(2)*K[1,2],K[1,1]])

    def quartic_factor(self,theta):
        theta = np.asarray(theta,dtype=float)
        if theta.shape != (8+self.nquadratic,) or not np.all(np.isfinite(theta)):
            raise ValueError(f'Expected {8+self.nquadratic} finite SOS parameters.')
        B = np.zeros((3,3))
        for value,(a,b) in zip(theta[2:8],self.FACTOR_PAIRS):
            B[a,b] = value
        return B

    def action_coefficients(self,theta):
        B = self.quartic_factor(theta)
        polynomial = self._gram_to_polynomial(B@B.T)
        kappas = self._quartic_basis_inverse@polynomial
        return np.r_[kappas,np.asarray(theta,dtype=float)[8:]]

    def action_parameter_jacobian(self,theta):
        B = self.quartic_factor(theta)
        jac = np.zeros((self.naction,6+self.nquadratic))
        for k,(a,b) in enumerate(self.FACTOR_PAIRS):
            dB = np.zeros((3,3));dB[a,b] = 1.
            dK = dB@B.T+B@dB.T
            jac[:5,k] = self._quartic_basis_inverse@self._gram_to_polynomial(dK)
        jac[5:,6:] = np.eye(self.nquadratic)
        return jac

    def bounds(self,quartic_max=100.,mass_max=20.):
        maximum = np.sqrt(quartic_max)
        return [(-5.,np.log(self.p.Lam)-.002),(-2.,2.)] \
            + [(0.,maximum) if a==b else (-maximum,maximum)
               for a,b in self.FACTOR_PAIRS] \
            + [(-float(mass_max),float(mass_max))]*self.nquadratic

    def initial_theta(self,alpha0=None,rho=1.,quartic=None,mixed_seed=0.):
        if alpha0 is None:alpha0=self.p.mu
        if quartic is None:quartic=max(self.p.g/4,.01)
        factor = [np.sqrt(quartic),0.,np.sqrt(quartic),0.,0.,np.sqrt(mixed_seed)]
        return np.r_[np.log(alpha0),np.log(rho),factor,np.zeros(self.nquadratic)]

    def embed_axis_couplings(self,gaussian_theta,axis_couplings):
        if len(axis_couplings)!=2 or np.any(np.asarray(axis_couplings)<0):
            raise ValueError('Two nonnegative axis couplings are required.')
        factor = [np.sqrt(axis_couplings[0]),0.,np.sqrt(axis_couplings[1]),0.,0.,0.]
        return np.r_[gaussian_theta,factor,np.zeros(self.nquadratic)]

    def stability_diagnostic(self,theta):
        B = self.quartic_factor(theta)
        K = B@B.T
        coeff = self._gram_to_polynomial(K)
        # Minimize p(t)/(1+t^2)^2 over t=x2/x1, including x1=0.
        from numpy.polynomial import Polynomial
        polynomial = Polynomial(coeff)
        stationary = polynomial.deriv()*Polynomial([1.,0.,1.]) \
            -4*Polynomial([0.,1.])*polynomial
        roots = stationary.trim(tol=1e-12).roots()
        real_roots = roots.real[abs(roots.imag)<1e-8]
        candidates = [coeff[-1],coeff[0]]
        candidates.extend((polynomial(real_roots)/(1+real_roots**2)**2).tolist())
        minimum = float(min(candidates))
        T_eigs = np.linalg.eigvalsh(self.quadratic_matrix(theta))
        # A semidefinite SOS quartic can acquire a negative quadratic along a
        # flat direction through Wick subtraction (e.g. :x1^2*x2^2:).  In that
        # boundary case the independent T alone is not a stability certificate.
        kappa=self.action_coefficients(theta)[:self.ndirections]
        effective_quadratic=self.quadratic_matrix(theta)/self.beta**2 \
            -(self.directions.T*(kappa*self.direction_covariances))@self.directions/(2*self.beta**4)
        effective_eigs=np.linalg.eigvalsh(effective_quadratic)
        coercive = minimum>1e-12*max(1.,np.linalg.norm(coeff))
        safe = bool(coercive or effective_eigs[0]>=-1e-12)
        return dict(sufficient_stability=safe,quartic_coercive=bool(coercive),
            minimum_leading_quartic_on_unit_circle=minimum,
            quartic_gram_eigenvalues=np.linalg.eigvalsh(K).tolist(),
            auxiliary_quadratic_eigenvalues=T_eigs.tolist(),
            Wick_subtracted_quadratic_eigenvalues=effective_eigs.tolist())

    def value_and_grad(self,z,theta,batch=512,fd_step=1e-5,gaussian_fd=True):
        value,base_gradient = GeneralAuxSphere.value_and_grad(self,z,theta,
            batch=batch,fd_step=fd_step,gaussian_fd=False)
        diagnostics = self.last_objective_diagnostics.copy()
        jac = self.action_parameter_jacobian(theta)
        gradient = np.r_[np.zeros(2),jac.T@base_gradient[2:]]
        grad_log_ess = np.r_[np.zeros(2),jac.T@diagnostics['grad_log_ess'][2:]]
        if gaussian_fd:
            for j in range(2):
                plus,minus = np.asarray(theta).copy(),np.asarray(theta).copy()
                plus[j]+=fd_step;minus[j]-=fd_step
                pval=self.evaluate(z,plus,True,batch=batch)
                mval=self.evaluate(z,minus,True,batch=batch)
                gradient[j]=(pval['energy']-mval['energy'])/(2*fd_step)
                grad_log_ess[j]=(np.log(pval['ess_fraction'])-np.log(mval['ess_fraction']))/(2*fd_step)
        self.freeze_parameters(theta);self.gaussian(theta[0])
        diagnostics['grad_log_ess']=grad_log_ess
        self.last_objective_diagnostics=diagnostics
        return value,gradient

    def parameter_metadata(self,theta):
        result=GeneralAuxSphere.parameter_metadata(self,theta)
        B=self.quartic_factor(theta);K=B@B.T
        result.update(family='general_binary_SOS_auxiliary',
            quartic_factor=B.tolist(),quartic_gram=K.tolist(),
            quartic_polynomial_coefficients=self._gram_to_polynomial(K).tolist(),
            quartic_nonnegative_by_construction=True,
            action_convention='U2=x.T T x/(2 beta^2); U4=:z.T(B B.T)z:/(24 beta^4), z=(x1^2,x2^2,sqrt2*x1*x2)',
            quartic_direction_decomposition=result.pop('kappas'))
        return result


class QuadraticAbsorbedSOS(SOSAuxSphere):
    """Same SOS cPEPS, with the independent quadratic action integrated exactly.

    This changes the integration proposal and stable energy decomposition only.
    It requires the quadratic-only auxiliary integral and resulting Gaussian
    physical state to be normalizable.  If they are not, the full quartic state
    may still exist and must be sampled using the unabsorbed/HMC formulation.
    """
    def set_responses(self,specs=None,beta=None):
        super().set_responses(specs,beta)
        self._absorbed_key=None
        return self

    def gaussian(self,log_alpha_zero):
        theta=self.frozen_theta
        tau=self.quadratic_matrix(theta)/self.beta**2
        key=(float(log_alpha_zero),float(self._logrho),*tau.ravel())
        if getattr(self,'_absorbed_key',None)==key:
            return self._absorbed_gaussian
        old=GeneralAuxSphere.gaussian(self,log_alpha_zero)
        a=old.copy()
        Ginv=np.array([np.diag(1/G) for G in self.Gmulti.T])
        precision=Ginv+tau
        # Cholesky checks are deliberately explicit: an invalid proposal does
        # not imply that a quartic-stabilized wavefunction is invalid.
        try:
            np.linalg.cholesky(precision)
        except np.linalg.LinAlgError as error:
            raise ValueError('Quadratic-only auxiliary proposal is not positive; use unabsorbed sampling.') from error
        G=np.linalg.inv(precision)
        response=np.einsum('nij,jn->in',G,self.gamma)
        P=np.einsum('in,in->n',self.gamma,response)
        alpha=old['alpha']+old['P']-P
        if np.any(alpha<=0):
            raise ValueError('Quadratic-only physical Gaussian is not normalizable; use unabsorbed sampling.')
        at=old['at'].copy()
        for l in range(self.L+1):
            at[l]=alpha[l*l]
        delta=at-self.art
        eg=float(np.sum(self.deg*self.At*delta**2/(4*at)))
        dc=float(np.sum(self.deg*self.Ft**2*(-delta)/(2*at*self.art))/self.area)
        B=alpha+P
        Ct=G+np.einsum('in,jn->nij',response,response)/alpha[:,None,None]
        a.update(alpha=alpha,at=at,P=P,B=B,D=self.A*(self.a_ref**2-alpha**2),
            eg=eg,dc=dc,cs=dc-np.sum(self.F**2*P/(2*alpha*B))/self.area,
            chol=np.linalg.cholesky(Ct),minus_chol=np.linalg.cholesky(G),
            plus_covariance=Ct,minus_covariance=G,physical_responses=response,
            original_alpha=old['alpha'],original_P=old['P'])
        self._absorbed_key,self._absorbed_gaussian=key,a
        return a

    def arrays(self,z,theta,observables=False,derivatives=False):
        self.freeze_parameters(theta)
        coeffs=self.action_coefficients(theta).copy()
        coeffs[self.ndirections:]=0.
        a=self.gaussian(theta[0])
        t=np.einsum('nij,bjn->bin',a['chol'],z[:,0])
        d=np.einsum('nij,bjn->bin',a['minus_chol'],z[:,1])
        x,xp=(t+d)/np.sqrt(2),(t-d)/np.sqrt(2)
        Sf,Hf,Hpf=self._features(x,xp,physical_responses=a['physical_responses'])
        Sf[:,self.ndirections:]=0.;Hf[:,self.ndirections:]=0.;Hpf[:,self.ndirections:]=0.
        S=Sf@coeffs
        h,hp=np.einsum('ban,a->bn',Hf,coeffs),np.einsum('ban,a->bn',Hpf,coeffs)
        m=np.sum(self.gamma*t,axis=1)/(np.sqrt(2)*a['B'])
        v=(m*self.F)@self.Y;v2=v*v
        v2int,v4int=v2@self.w,(v2*v2)@self.w
        normal2=v2int+self.area*a['cs']
        normal4=v4int+6*a['cs']*v2int+3*self.area*a['cs']**2
        free=a['eg']+.5*np.sum(a['D']*(m*m-a['P']/(2*a['alpha']*a['B'])),axis=1)
        ebase=free+self.p.r/2*normal2+self.p.g/24*normal4
        e=ebase+.5*np.sum(self.A*h*hp,axis=1)
        known=a['eg']+self.area*(self.p.r*a['dc']/2+self.p.g*a['dc']**2/8)
        out=dict(S=S,e=e,ebase=ebase,known_energy=known,a=a)
        if derivatives:
            de=.5*np.einsum('n,ban,bn->ba',self.A,Hf,hp)
            de+=.5*np.einsum('n,bn,ban->ba',self.A,h,Hpf)
            out.update(dS=Sf,de=de)
        if observables:
            var0,m0=1/(2*a['B'][0]),m[:,0]
            out.update(m2=m0*m0+var0,m4=m0**4+6*var0*m0*m0+3*var0**2,
                normal2=normal2,normal4=normal4,v=v,m=m,
                known_m2=1/(2*a['alpha'][0]),known_m4=3/(4*a['alpha'][0]**2))
        return out

    def gaussian_energy_control_matrix(self,theta=None):
        """Exact Gaussian mean of the quartic derivative-energy polynomial.

        For internal fourth-power coefficients kappa, the mean kinetic insertion
        is kappa.T Q kappa.  Q includes beta^-8 and the physical A operator.
        The 2L+1 point Legendre integral is exact for the degree-4L polynomial.
        """
        if theta is not None:
            self.freeze_parameters(theta)
        a=self.gaussian(self.frozen_theta[0])
        if 'quartic_energy_control_matrix' in a:
            return a['quartic_energy_control_matrix']
        from scipy.special import roots_legendre
        nodes,weights=roots_legendre(2*self.L+1)
        leg=np.polynomial.legendre.legvander(nodes,self.L)
        idx=np.arange(self.L+1)**2
        degeneracy=2*np.arange(self.L+1)+1
        source=self.directions@a['physical_responses'][:,idx]
        noise=np.einsum('da,lab,db->dl',self.directions,
            a['minus_covariance'][idx],self.directions)
        variance=np.sum(degeneracy[None,:]*(noise+source**2/(2*a['alpha'][idx])),axis=1)/self.area
        mismatch=variance-self.direction_covariances
        Q=np.empty((self.ndirections,self.ndirections))
        for d in range(self.ndirections):
            for e in range(d,self.ndirections):
                product=degeneracy*source[d]*source[e]/self.area
                K=leg@(product/(2*a['alpha'][idx]))
                response=leg@(product*self.A[idx])
                value=self.area**2/(144*self.beta**8)*np.sum(weights*response*
                    (6*K**3+9*mismatch[d]*mismatch[e]*K))
                Q[d,e]=Q[e,d]=value
        a['quartic_energy_control_matrix']=Q
        a['direction_proposal_variances']=variance
        return Q

    def value_and_grad(self,z,theta,batch=512,fd_step=1e-5,gaussian_fd=True):
        value,gradient=SOSAuxSphere.value_and_grad(self,z,theta,batch,fd_step,gaussian_fd)
        diagnostics=self.last_objective_diagnostics.copy()
        grad_log_ess=diagnostics['grad_log_ess'].copy()
        for j in range(8,len(theta)):
            plus,minus=np.asarray(theta).copy(),np.asarray(theta).copy()
            plus[j]+=fd_step;minus[j]-=fd_step
            pval=self.evaluate(z,plus,True,batch=batch)
            mval=self.evaluate(z,minus,True,batch=batch)
            gradient[j]=(pval['energy']-mval['energy'])/(2*fd_step)
            grad_log_ess[j]=(np.log(pval['ess_fraction'])-np.log(mval['ess_fraction']))/(2*fd_step)
        self.freeze_parameters(theta);self.gaussian(theta[0])
        diagnostics['grad_log_ess']=grad_log_ess
        self.last_objective_diagnostics=diagnostics
        return value,gradient

    def parameter_metadata(self,theta):
        result=SOSAuxSphere.parameter_metadata(self,theta)
        a=self.gaussian(theta[0])
        result.update(integration_proposal='independent auxiliary quadratic integrated analytically',
            underlying_state_class='SOSAuxSphere',gaussian_parameter_alpha0=float(np.exp(theta[0])),
            effective_gaussian_alpha0=float(a['alpha'][0]),
            quadratic_absorption_preserves_B_max_error=float(np.max(abs(
                a['B']-(a['original_alpha']+a['original_P'])))))
        return result

    def action_and_grad_z(self,z,theta):
        self.freeze_parameters(theta);a=self.gaussian(theta[0])
        coeffs=self.action_coefficients(theta)
        t=np.einsum('nij,bjn->bin',a['chol'],z[:,0])
        d=np.einsum('nij,bjn->bin',a['minus_chol'],z[:,1])
        x,xp=(t+d)/np.sqrt(2),(t-d)/np.sqrt(2)
        gx,gxp=np.zeros_like(x),np.zeros_like(xp);S=np.zeros(len(z))
        for k,(v,C) in enumerate(zip(self.directions,self.direction_covariances)):
            kappa=coeffs[k]
            if kappa==0:continue
            y=np.einsum('a,ban->bn',v,x)@self.Y
            yp=np.einsum('a,ban->bn',v,xp)@self.Y
            y2,yp2=y*y,yp*yp
            S+=kappa*((y2*y2+yp2*yp2-6*C*(y2+yp2))@self.w)/(24*self.beta**4)
            dy=kappa*((y*y2-3*C*y)*self.w)@self.Y.T/(6*self.beta**4)
            dyp=kappa*((yp*yp2-3*C*yp)*self.w)@self.Y.T/(6*self.beta**4)
            gx+=v[None,:,None]*dy[:,None,:];gxp+=v[None,:,None]*dyp[:,None,:]
        gt,gd=(gx+gxp)/np.sqrt(2),(gx-gxp)/np.sqrt(2)
        gz=np.empty_like(z)
        gz[:,0]=np.einsum('nij,bin->bjn',a['chol'],gt)
        gz[:,1]=np.einsum('nij,bin->bjn',a['minus_chol'],gd)
        return S,gz


class FullControlSOS(QuadraticAbsorbedSOS):
    """Identical state/proposal with the exact full-polynomial energy control."""
    def arrays(self,z,theta,observables=False,derivatives=False):
        out=QuadraticAbsorbedSOS.arrays(self,z,theta,observables,derivatives)
        kappa=self.action_coefficients(theta)[:self.ndirections]
        Q=self.gaussian_energy_control_matrix(theta)
        out['known_base_energy']=out['known_energy']
        out['known_energy']+=float(kappa@Q@kappa)
        out['ebase']=out['e']
        if derivatives:
            out['dknown_energy']=np.r_[2*Q@kappa,np.zeros(self.nquadratic)]
        return out

    def value_and_grad(self,z,theta,batch=512,fd_step=1e-5,gaussian_fd=True):
        theta=np.asarray(theta,dtype=float)
        parts=[self.arrays(z[k:k+batch],theta,derivatives=True)
               for k in range(0,len(z),batch)]
        S,e,dS,de=[np.concatenate([p[key] for p in parts]) for key in ('S','e','dS','de')]
        known=parts[0]['known_energy'];dknown=parts[0]['dknown_energy']
        prob=np.exp(-S-logsumexp(-S));raw=float(prob@e)
        dp=-prob[:,None]*(dS-prob@dS)
        draw=prob@de+e@dp
        mean=float(e.mean());center=e-mean
        variance=float(np.mean(center**2))
        weighted_variance=float(prob@((e-raw)**2))
        cv_raw=weighted_variance/variance if variance>1e-30 else 0.
        cv=float(np.clip(cv_raw,0.,1.))
        correction=mean-known
        dcv=np.zeros(self.naction)
        if 0<cv_raw<1:
            dvw=(e*e)@dp+2*(prob*e)@de-2*raw*draw
            dvu=2*center@de/len(z)
            dcv=(dvw*variance-weighted_variance*dvu)/variance**2
        grad_action=draw-dcv*correction-cv*(de.mean(axis=0)-dknown)
        jac=self.action_parameter_jacobian(theta)
        gradient=np.r_[np.zeros(2),jac.T@grad_action]
        grad_log_ess=np.r_[np.zeros(2),jac.T@(2*((prob*prob)@dS/(prob@prob)-prob@dS))]
        value=raw-cv*correction
        fd_indices=list(range(8,len(theta)))
        if gaussian_fd:
            fd_indices=[0,1]+fd_indices
        for j in fd_indices:
            plus,minus=theta.copy(),theta.copy();plus[j]+=fd_step;minus[j]-=fd_step
            pval=self.evaluate(z,plus,True,batch=batch);mval=self.evaluate(z,minus,True,batch=batch)
            gradient[j]=(pval['energy']-mval['energy'])/(2*fd_step)
            grad_log_ess[j]=(np.log(pval['ess_fraction'])-np.log(mval['ess_fraction']))/(2*fd_step)
        self.freeze_parameters(theta);self.gaussian(theta[0])
        raw_influence=len(z)*prob*(e-raw)
        controlled_influence=raw_influence-cv*center
        self.last_objective_diagnostics=dict(ess_fraction=float(1/(len(z)*(prob@prob))),
            grad_log_ess=grad_log_ess,energy_control_coefficient=cv,raw_energy=raw,
            normalized_weight_max=float(prob.max()),full_polynomial_control_mean=float(known),
            influence_variance_ratio=float(np.var(controlled_influence)/np.var(raw_influence))
                if np.var(raw_influence)>1e-30 else 0.)
        return float(value),gradient

    def parameter_metadata(self,theta):
        result=QuadraticAbsorbedSOS.parameter_metadata(self,theta)
        kappa=self.action_coefficients(theta)[:self.ndirections]
        Q=self.gaussian_energy_control_matrix(theta)
        result.update(energy_control='exact full polynomial insertion under Gaussian proposal',
            gaussian_quartic_derivative_energy_control=float(kappa@Q@kappa),
            underlying_state_class='SOSAuxSphere')
        return result

    def evaluate(self,z,theta,details=False,batch=512):
        result=GeneralAuxSphere.evaluate(self,z,theta,details,batch)
        if details:
            result['full_polynomial_control_mean']=result['gaussian_energy']
            result['gaussian_energy']-=result['gaussian_quartic_derivative_energy_control']
        return result
