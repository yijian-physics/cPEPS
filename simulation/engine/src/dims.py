import numpy as np
from collections import Counter
def multis(K,low=1):
 yield ()
 for l in range(low,K):
  for tail in multis(K-l-1,l):yield (l,)+tail
def count(M):
 from math import prod
 a=np.array([1])
 for l,n in Counter(M).items():
  z=[np.array([0]*(2*l*k+1)) for k in range(n+1)]
  z[0][0]=1
  for j in range(2*l+1):
   for k in range(1,n+1):
    r=z[k-1];z[k][j:j+len(r)]+=r
  a=np.convolve(a,z[-1])
 h=np.r_[a[len(a)//2:],0]
 return h[:-1]-h[1:]
if __name__=='__main__':
 M=[(s,count(s)) for s in multis(22)]
 for G in range(11,23):
  dims=np.zeros((7,2),int);ls=np.zeros(7,int)
  for s,m in M:
   if sum(s)+len(s)>G:continue
   for j,x in enumerate(m[:7]):
    if x==0 or (sum(s)+j)%2:continue
    ls[j]=max(ls[j],max(s,default=0))
    for p in range(G-sum(s)-len(s)+1):dims[j,(p+len(s))%2]+=x
  print(G,dims.ravel(),ls,'Gb',round((dims**2*np.arange(1,14,2)[:,None]).sum()*12288*4/1e9,2))
