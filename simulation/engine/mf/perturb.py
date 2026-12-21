from features import *
from functools import lru_cache
def pointers(*v):
 for a in v:assert a.flags.c_contiguous and a.dtype==np.float64
 return [a.ctypes.data for a in v]
@lru_cache(maxsize=None)
def polar(R,L,H):
 # Real harmonics with the normalization of the archived sampler.
 z,w=roots_legendre(2*L+1);z=z[:L+1]
 area=4*np.pi*R**2
 p=np.empty(((H+1)**2,L+1));a=np.ones_like(z)/np.sqrt(area)
 for j in range(H+1):
  if j:a=-np.sqrt((2*j+1)/(2*j))*np.sqrt(1-z*z)*a
  q=a*np.sqrt(1+(j>0));prev=0.
  for l in range(j,H+1):
   if l>j:
    u=np.sqrt((4*l*l-1)/(l*l-j*j))
    v=np.sqrt((2*l+1)/(2*l-3)*((l-1)**2-j*j)/(l*l-j*j))
    prev,q=q,u*z*q-v*prev
   if j:p[l*l+2*j-1:l*l+2*j+1]=q
   else:p[l*l]=q
 return p,w[:L+1]*(area/(2*(4*L+4)))
