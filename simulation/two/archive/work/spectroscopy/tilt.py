"""Independent validation of ALL terms in the final local energy. No fitting."""
import numpy as np

from scipy.linalg import expm
def rotate(x,L,t):
    # Standard complex m basis and rotation about y. Trigonometric basis as in Bulk.
    result=x.copy()
    for l in range(1,L+1):
        u=x[l*l:(l+1)**2]
        v=np.zeros(2*l+1,complex);v[l]=u[0]
        v[l+1:]=(u[1::2]-1j*u[2::2])/np.sqrt(2.)
        v[:l]=(v[l+1:].conj()*(-1.)**np.arange(1,l+1))[::-1]
        m=np.arange(-l,l)
        J=np.diag(np.sqrt((l-m)*(l+m+1)),-1)
        g=expm((J.T-J)*t*.5)@v
        y=result[l*l:(l+1)**2]
        y[0]=g[l].real;y[1::2]=np.sqrt(2.)*g[l+1:].real;y[2::2]=-np.sqrt(2.)*g[l+1:].imag
    return result
