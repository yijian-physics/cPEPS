"""Free auxiliary correlation scales and source strength, keeping physical H fixed.

This is a parameter wrapper, not a changed wavefunction formula. The final three
coordinates are logarithms of two positive auxiliary poles and a positive source
strength beta. A frozen record also includes the inner model's complete state,
so observables can be reproduced without any wrapper-specific convention.
"""
from __future__ import annotations
import numpy as np
from general_auxiliary import QuadraticAbsorbedSOS

class ResponseOptimizedSOS:
    def __init__(self,inner):
        self.inner=inner
        if inner.channels!=2 or any(kind!='single' for kind,s in inner.specs):
            raise ValueError('This wrapper starts with two single-resolvent fields.')
        self.parameter_names=inner.parameter_names+['log_aux_pole0','log_aux_pole1','log_source_beta']

    def __getattr__(self,name):
        return getattr(self.inner,name)

    def split(self,theta):
        theta=np.asarray(theta,dtype=float)
        if theta.shape!=(len(self.parameter_names),):
            raise ValueError('Wrong response-optimized parameter count.')
        return theta[:-3],np.exp(theta[-3:-1]),float(np.exp(theta[-1]))

    def freeze_parameters(self,theta):
        base,poles,beta=self.split(theta)
        specs=[('single',float(s)) for s in poles]
        if specs!=self.inner.specs or beta!=self.inner.beta:
            self.inner.set_responses(specs,beta)
        self.inner.freeze_parameters(base)
        self.frozen_theta=np.asarray(theta).copy()
        return self

    def gaussian(self,log_alpha):
        return self.inner.gaussian(log_alpha)

    def lift(self,theta):
        return np.r_[theta,np.log([s for _,s in self.inner.specs]),np.log(self.inner.beta)]

    def bounds(self,quartic_max=100.,mass_max=20.):
        return self.inner.bounds(quartic_max,mass_max)+[(np.log(.25),np.log(256.))]*2+[(np.log(.5),np.log(32.))]

    def arrays(self,z,theta,observables=False,derivatives=False):
        self.freeze_parameters(theta)
        return self.inner.arrays(z,self.split(theta)[0],observables,derivatives)

    def evaluate(self,z,theta,details=False,batch=512):
        self.freeze_parameters(theta)
        result=self.inner.evaluate(z,self.split(theta)[0],details,batch)
        if details:result.update(self.parameter_metadata(theta))
        return result

    def value_and_grad(self,z,theta,batch=512,fd_step=1e-5):
        self.freeze_parameters(theta)
        value,base_gradient=self.inner.value_and_grad(z,self.split(theta)[0],batch,fd_step)
        diagnostics=self.inner.last_objective_diagnostics.copy()
        gradient=np.r_[base_gradient,np.zeros(3)]
        grad_log_ess=np.r_[diagnostics['grad_log_ess'],np.zeros(3)]
        for j in range(len(theta)-3,len(theta)):
            plus,minus=np.asarray(theta).copy(),np.asarray(theta).copy()
            plus[j]+=fd_step;minus[j]-=fd_step
            p=self.evaluate(z,plus,True,batch);m=self.evaluate(z,minus,True,batch)
            gradient[j]=(p['energy']-m['energy'])/(2*fd_step)
            grad_log_ess[j]=(np.log(p['ess_fraction'])-np.log(m['ess_fraction']))/(2*fd_step)
        self.freeze_parameters(theta);self.gaussian(theta[0])
        diagnostics['grad_log_ess']=grad_log_ess
        self.last_objective_diagnostics=diagnostics
        return value,gradient

    def parameter_metadata(self,theta):
        self.freeze_parameters(theta)
        base,poles,beta=self.split(theta)
        frozen=self.inner.parameter_metadata(base)
        return dict(frozen,model_class='ResponseOptimizedSOS',
                    family='general_SOS_with_free_auxiliary_responses',
                    theta=np.asarray(theta).tolist(),theta_layout=self.parameter_names,
                    base_model=frozen,optimized_auxiliary_poles=poles.tolist(),optimized_beta=beta)

    def action_and_grad_z(self,z,theta):
        self.freeze_parameters(theta)
        return self.inner.action_and_grad_z(z,self.split(theta)[0])

    @classmethod
    def from_record(cls,record):
        import general_auxiliary as ga
        saved=record['base_model'];klass=getattr(ga,saved['model_class'])
        inner,base=klass.from_record(saved)
        wrapper=cls(inner);theta=np.asarray(record['theta'],float)
        wrapper.freeze_parameters(theta)
        return wrapper,theta
