import numpy as np
def shift(kind,R,L):
 """Shift in mass-like term on replacing the high vacuum by three poles.
 Outside the square on the torus count endpoints with weight four."""
 def term(q):
  r=((np.sqrt(q+16)-np.sqrt(q+.25))/(np.sqrt(q+16)+np.sqrt(q+.25)))**7
  return -r/((1+r)*np.sqrt((q+.25)/(1+q/16))*(1+q/16)**2)
 ks=np.arange(L+1,1025,dtype=float)
 if kind=='s':v=np.dot(2*ks+1,term(ks*(ks+1)/R**2))
 else:
  v=0.
  for k in ks:
   f=term((k**2+np.arange(k+1)**2)*np.pi/R**2)
   v+=8*f.sum()-4*(f[0]+f[-1])
 return 29*v/(4*np.pi*R**2)
