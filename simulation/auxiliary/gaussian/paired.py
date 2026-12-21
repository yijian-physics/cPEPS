"""Reweight the same HMC proposal into nested fits. Run with work/env.sh sourced."""
from config import f, par, np, tmp, out
from pathlib import Path
from scipy.linalg import eigh
from scipy.optimize import minimize
import sys, time, json, copy, hashlib, gc
D=Path(__file__).resolve().parent
def log(*a):
 print(time.strftime('%H:%M:%S'),*a,flush=True)
def fit(c,B,t,dm,n,reg,p=7):
    # Fit t[0:n] with the other coordinates fixed. Only controls trained on the training data enter.
    def fg(x,o=144):
        return f.rat.grad_chunk(c,B,x,dm,o=o,p=p)
    e,g=fg(t)[:2]
    h=1.e-4
    dg=np.stack([(fg(t+v)[1]-g)/h for v in np.eye(11)[:n]*h])
    H=(dg[:,:n]+dg[:,:n].T)*.5
    vec=np.linspace(1,-1,11);vec[n:]=0
    fd=abs((fg(t+vec*h)[0]-fg(t-vec*h)[0])/(2*h)-g@vec)
    trials=[]
    for fac in [.65,1.3,2.6,5.2,10.4]:
        P=reg*fac
        A=f.de.precond(H,P,n)
        def cost(u):
            dt=A@u;x=t+dt
            if max(abs(x[:8]))>.92 or max(abs(x[8:]))>2.0:return e+1+.5*u@u,u
            v,G=fg(x)[:2]
            return v+.5*(P*dt)@dt,A.T@(G+P*dt)
        result=minimize(cost,np.zeros(n),jac=True,method='BFGS',options=dict(gtol=1.5e-6,maxiter=56))
        x=t+A@result.x
        value,g0,v=fg(x,192)[:3]
        ess=f.rat.support(c,x,v,192)
        gh=abs(fg(x,256)[0]-value)
        grad=max(abs(A.T@(g0+P*(x-t))))
        ok=bool(ess[0]>.65 and ess[1]>.50 and grad<1.e-4 and gh<1.e-6 and fd<1.e-5 and max(abs(x[:8]))<.91 and max(abs(x[8:]))<1.99)
        trials.append(dict(fac=fac,grad=grad,ess=ess,gh=gh,fd=fd,energy=value,ok=ok,nfev=result.nfev))
        if ok:break
    assert ok,trials
    return x,dict(n=n,reg=P,initial=t,trials=trials)
