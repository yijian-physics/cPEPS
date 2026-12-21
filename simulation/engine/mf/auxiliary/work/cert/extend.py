from trial import *
from scipy.special import roots_legendre,lpmv,gammaln
from numpy.polynomial.legendre import legvander
import ctypes as ct,functools
dll=ct.CDLL(str(root/'layers.so'))
dll.layer.argtypes=[ct.c_int]*7+[ct.c_double]*2+[ct.c_void_p]*9
dll.layer.restype=None
@functools.lru_cache(maxsize=128)
def grid(R,G,M):
    assert G<128 and M<=125
    x,w=roots_legendre(2*G+1)
    area=4*np.pi*R*R
    z=np.empty(((M+1)**2,G+1))
    for m in range(M+1):
        li=np.arange(m,M+1)
        norm=np.sqrt((2*li+1)*(1+(m>0))/area)*np.exp(
                .5*(gammaln(li-m+1)-gammaln(li+m+1)))
        a=norm[:,None]*lpmv(m,li[:,None],x[:G+1])
        if m:
            z[li**2+2*m-1]=a;z[li**2+2*m]=a
        else:z[li**2]=a
    return z,w[:G+1]*(area/(2*(4*G+4)))
def repeat(a):return np.repeat(a,2*np.arange(len(a))+1)
class Extended(Model):
    pass
