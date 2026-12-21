"""Numerical contractions of the mixed-parity uniform mode between normalized Ritz vectors."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
from scipy.linalg import eigh,block_diag
def projection(channels,omega,p=7):
 # X maps odd total parity into even, Y maps even to odd.
 # Only the zero-mean control uses a projected z. The observation is exact.
 t,w=np.polynomial.legendre.leggauss(64)
 z=np.pi*t/omega
 C=np.cos(np.outer(t*np.pi,np.arange(p)))
 S=np.sin(np.outer(t*np.pi,.5+np.arange(p)))
 def one(A,B):return (A.T@(B*(w*z)[:,None]))/((A*A).T@w)[:,None]
 cs=one(C,S);sc=one(S,C)
 X=block_diag(*(sc if len(c)%2 else cs for c in channels))
 Y=block_diag(*(cs if len(c)%2 else sc for c in channels))
 return X,Y

def replicas(A,block=2):
 A=A.reshape(-1,block,*A.shape[1:]).mean(1)
 return np.concatenate([A.mean(0,keepdims=True),(A.sum(0)-A)/(len(A)-1)])

def cov(y):
 y=np.atleast_2d(y)[:,1:];n=y.shape[1]
 z=y-y.mean(1,keepdims=True)
 return (n-1)/n*z@z.T

def estimate(E,O,A,channels,omega,dm=0.,block=2):
 # E and O arrays [nblocks, 3, dim, dim] before making jackknife replicas.
 # Matrix order N,H,V. A contains N_even_raw, N_odd_raw and Z(e,o).
 p=E.shape[-1]//len(channels)
 X,Y=projection(channels,omega,p)
 Z=A[:,2]+.5*((E[:,0]-A[:,0])@X+Y.T@(O[:,0]-A[:,1]))
 e,o,z,raw=map(lambda b:replicas(b,block),[E,O,Z,A[:,2]])
 def U(B,i):
  return np.stack([eigh(H+dm*V,N,subset_by_index=(0,i))[1] for N,H,V in B])
 v=U(e,1).transpose(0,2,1);u=U(o,0)
 def pair(T):return np.abs((v@T@u)[:,:,0].T)
 a,b=pair(z)
 a0,b0=pair(raw)
 h=v@e[:,2]@v.transpose(0,2,1)
 q=(u.transpose(0,2,1)@o[:,2]@u)[:,0,0]-h[:,0,0]
 r=np.abs(h[:,0,1])
 return dict(odd=b/a,odd_raw=b0/a0,den=a,num=b,CssE=q/r,CeeE=(h[:,1,1]-h[:,0,0])/r,diff=b/a-q/r,change=b/a-b0/a0)
