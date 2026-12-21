from pathlib import Path
import ctypes as ct,functools,numpy as np
from extend import grid
root=Path(__file__).resolve().parent
taillib=ct.CDLL(str(root/'_tail.so'))
taillib.moments.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
taillib.moments.restype=None
def moments(m,x,z=None):
    shape=x.shape[:-1];L=m.L;G=(6*L+2)//4
    p,w=grid(m.R,G,L);xx=np.ascontiguousarray(x)
    if z is not None:zz=np.ascontiguousarray(z)
    q=np.empty(shape+(8,))
    taillib.moments(q.size//8,L,G,p.ctypes.data,w.ctypes.data,xx.ctypes.data,None if z is None else zz.ctypes.data,q.ctypes.data)
    return np.moveaxis(q,-1,0)
@functools.lru_cache(maxsize=256)
def hi(R,L):
    l=np.arange(L+1,65537)
    q=l*(l+1)/R**2;A=1+q/16;w=np.sqrt((q+.25)*A)
    k=.5/(w*A)
    c=(np.sum(k*(2*l+1))+32*R**4/65537**2)/(4*np.pi*R**2)
    return c+1e-12,k[0]*(1+1e-12),w[0]*(1-1e-12)
def transfer(m,x,h,twist=False):
    c,d,w0=hi(m.R,m.L)
    # Single scalar shift for the sum over slices is used for open paths, so every separation is h.
    dn=d/np.tanh(w0*h/2)
    if twist:assert h*x.shape[0]*w0>75
    b=58/6;C=m.b.wick;a=m.r-29*C
    X2,X4,X6=moments(m,x*m.b.F)[:3]
    v=.5*a*X2+b/4*X4+m.b.constant
    # Conditional E[|V'|^2], bound the tiny trace seam distortion by a polynomial envelope.
    JJ=b*b*X6+(2*a*b+9*b*b*c)*X4+(a*a+6*a*b*c+18*b*b*c*c)*X2+m.area*(c*a*a+6*b*b*c**3)
    # c is an upper bound. Derivative w.r.t. c of E[g'^2] at fixed Wick subtraction
    # in the low polynomial is a sum of squares. The following pad covers the seam and roundoff.
    JJ+=1.e-10*(m.area+X6)
    kappa=h*dn*(29*c-a);assert kappa<1
    extra=.5*h*h*dn*JJ/(1-kappa)
    if twist:extra+=h*1.e-12*(m.area+X2)
    # Global lower bound for the interaction (extend the Wick variance upwards).
    C0=C+c
    low=m.area*(-m.r*C0/2+58*C0*C0/8-1.5*(m.r-29*C0)**2/58)
    return v,extra,low
def wickbounds(m,M,cov,damper):
    c,d,W=hi(m.R,m.L)
    # factor exp(-W*t) stripped. Each extra high Wick leg contributes another exp(-W*t)
    a=m.r-29*cov; b=58/6
    x2,x4,x6,z2,zx2,zx4,U,T=M
    # k! norm^2 bound via Schur products of the positive high covariance
    r=c*damper**2
    v1=b*b*np.maximum(U,0.)
    v2=2*r*(.25*a*a*m.area+1.5*a*b*x2+2.25*b*b*x4)
    v3=6*r*r*b*b*x2
    v4=24*r**3*(b/4)**2*m.area
    dz=9*b*b*np.maximum(T,0.)+18*r*b*b*zx2+6*r*r*b*b*z2
    return d*np.array([v1+v2+v3+v4,3*v1+9*v2+27*v3+81*v4,dz])
