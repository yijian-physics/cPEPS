"""Reconstruct Table I at R=3 and the scalar-descendant checks from blocked data."""
from pathlib import Path
import numpy as np, csv
from scipy.linalg import eigh

here=Path(__file__).parent
transpose=lambda a: a.swapaxes(-2,-1)
def jack(x):
    return np.concatenate([x.sum(0,keepdims=True),x.sum(0,keepdims=True)-x])
def se(a):
    return np.sqrt(len(a)-2)*np.std(a[1:],axis=0)
def statistics(matrix,ins):
    S,H=np.moveaxis(jack(matrix),2,0)
    B=transpose(np.linalg.inv(np.linalg.cholesky(S)))
    A=transpose(B)@H@B
    E,q=np.linalg.eigh(.5*(A+transpose(A)))
    U=B@q
    np.testing.assert_allclose(transpose(U)@S@U,np.broadcast_to(np.eye(8),S.shape),atol=1.e-10)
    D=3*(E-E[:,0,0,None,None])/(E[:,4,0]-E[:,0,0])[:,None,None]
    phi,v0,v1=np.moveaxis(jack(ins),1,0)
    even,odd=U[:,0],U[:,1]
    X=transpose(even)@phi@odd
    A=transpose(even)@v0@even
    B=transpose(odd)@v1@odd
    sig,eps=D[:,1,0],D[:,0,1]
    x=np.abs(X[:,1,0]/X[:,0,0])
    v=(B[:,0,0]-A[:,0,0])/np.abs(A[:,0,1])
    y=(A[:,1,1]-A[:,0,0])/np.abs(A[:,0,1])
    # Cross-check the full-data matrix elements using a direct generalized solver.
    def vec(k):return eigh((H[0,k]+H[0,k].T)/2,S[0,k])[1]
    a,b=vec(0),vec(1)
    X0=a.T@phi[0]@b;V0=a.T@v0[0]@a;V1=b.T@v1[0]@b
    np.testing.assert_allclose([x[0],v[0],y[0]], [abs(X0[1,0]/X0[0,0]),
        (V1[0,0]-V0[0,0])/abs(V0[0,1]),(V0[1,1]-V0[0,0])/abs(V0[0,1])],rtol=2e-11)
    return dict(sigma=sig,epsilon=eps,phi_sse=x,V_sse=v,V_eee=y,
        diff_sse=x-v,spacing_sigma=D[:,3,0]-sig,spacing_epsilon=D[:,2,0]-eps,
        sigma20=D[:,1,1],sigma22=D[:,5,0] if D.shape[1]>5 else np.nan*eps)
