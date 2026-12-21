"""Fit from the physical Hamiltonian or, separately, compress a saved reference."""
from features import *
from scipy.optimize import least_squares, minimize, brentq
from scipy.special import softmax,logsumexp

def data(js,deriv=False):
    groups=[]
    for j in js:
        with np.load(draw.dest/f'block{j}.npz') as a,np.load(draw.dest/f'f{j}.npz') as f:
            assert np.max(abs(a['ll']-f['ll']))<1e-10
            groups.append(dict(**a,**{k:f[k] for k in f if k!='ll' and (deriv or k not in ('D','H'))}))
    return SimpleNamespace(**{k:np.concatenate([g[k] for g in groups]) for k in groups[0]})

def coef(idx,theta):
    b=np.zeros(len(names));b[idx]=theta;return b

def solve(d,idx,mode='VMC'):
    F=d.F[:,idx]
    sz=F.std(0);X=F/sz
    lo=np.where(np.array(idx)>=5,0.,-np.inf)
    if mode=='overlap':
        r=softmax(d.ll-2*d.ref)
        X0=X-r@X;y=d.ref-r@d.ref
        z=least_squares(lambda a:(X0@a-y)*np.sqrt(r),np.zeros(len(idx)),
                      jac=lambda a:X0*np.sqrt(r)[:,None],bounds=(lo,np.inf),ftol=1e-12).x
        def objective(a):
            u=X@a
            l=d.ll-d.ref-u;k=d.ll-2*u
            return logsumexp(k)-2*logsumexp(l)+logsumexp(d.ll-2*d.ref), 2*X.T@(softmax(l)-softmax(k))
        z=minimize(objective,z,method='L-BFGS-B',jac=True,bounds=list(zip(lo,[None]*len(lo))),
                 options=dict(gtol=1.e-10,ftol=1.e-14,maxiter=500)).x
        return coef(idx,z/sz)
    D=d.D[:,idx]/sz;H=d.H[:,idx][:,:,idx]/sz/sz[:,None]
    def fields(z):
        w=softmax(d.ll-2*(X@z));h=H@z;e=d.V+(D-.5*h)@z
        return w,e,D-h
    # Starting point follows the existing residual-based fit, with positivity of the quartic.
    z=np.zeros(len(idx))
    for i in range(8):
        w,e,J=fields(z);J-=w@J;e-=w@e
        z=la.solve((J.T*w)@J+1.e-10*np.eye(len(z)),J.T@(w*(J@z-e)),assume_a='pos')
        z=np.maximum(z,lo)
    if mode=='VMC':
        # Wavefunction variation gives dE/db_i=-2 Cov(O_i, E_local).
        def grad(z,jac=False):
            w,e,J=fields(z);C=X-w@X;e-=w@e
            if jac: return -2*(C.T*w)@(J-2*C*e[:,None])
            return -2*C.T@(w*e)
        res=least_squares(grad,z,jac=lambda a:grad(a,True),bounds=(lo,np.inf),gtol=1e-11,ftol=1e-12,xtol=1e-12)
        z=res.x
        if np.linalg.norm(res.fun)>1.e-6:print('nonstationary',idx,res.fun,flush=True)
    return coef(idx,z/sz)

def stats(d,b):
    u=d.F@b;w=softmax(d.ll-2*u);r=softmax(d.ll-2*d.ref)
    F=(np.sqrt(w)@np.sqrt(r))**2
    if hasattr(d,'D'):
        e=d.V+d.D@b-.5*np.einsum('bi,i->b',d.H@b,b)
        E=w@e;sd=np.sqrt(w@(e-E)**2)
    else:E=sd=np.nan
    return [F,E,sd,1/(w@w),w.max()]

def models():
    for k in range(5,13):
        for q in [[],[1],[1,2],[1,2,3],[0,1,2,3,4]]:
            yield q+[k]
if __name__=='__main__':
    tr=data(range(64),True)
    for idx in models():
        b=solve(tr,idx);c=solve(tr,idx,'overlap')
        print('/'.join(names[i] for i in idx),np.round(b[idx],5),np.round(stats(tr,b),6),np.round(stats(tr,c)[0],6),flush=True)
