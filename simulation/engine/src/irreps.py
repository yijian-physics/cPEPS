"""Complete real SO(3) polynomial multiplets. Symmetric powers within each shell, tensor products across shells."""
import numpy as np,math
from functools import lru_cache
from itertools import combinations_with_replacement
from collections import Counter
from scipy.linalg import qr
from dims import count,multis
cache=lru_cache(None)
@cache
def U(l):
 u=np.zeros((2*l+1,2*l+1),complex);u[l,0]=1
 for k in range(1,l+1):
  u[l+k,2*k-1:2*k+1]=np.array([1,1j])/np.sqrt(2)
  u[l-k]=(-1)**k*u[l+k].conj()
 return u
@cache
def cg(a,b,J):
 # A highest weight annihilated by total J+, followed by the normalized lowering recursion.
 assert abs(a-b)<=J<=a+b
 t=np.zeros((2*J+1,2*a+1,2*b+1))
 hi=t[-1];hi[J-b+a,2*b]=1.
 for m in range(J-b+1,a+1):
  n=J-m
  hi[m+a,n+b]=-hi[m-1+a,n+b+1]*math.sqrt((a-m+1)*(a+m)/((b-n)*(b+n+1)))
 hi/=np.linalg.norm(hi)
 for M in range(J,0,-1):
  q=t[M+J];r=t[M+J-1]
  r[:-1]+=q[1:]*np.sqrt(np.arange(1,2*a+1)*np.arange(2*a,0,-1))[:,None]
  r[:,:-1]+=q[:,1:]*np.sqrt(np.arange(1,2*b+1)*np.arange(2*b,0,-1))[None,:]
  r/=math.sqrt((J+M)*(J-M+1))
  t[J-M]=(-1)**(a+b-J)*q[::-1,::-1]
 z=(1j)**((a+b-J)%2)*np.einsum('mi,mab,aj,bk->ijk',U(J).conj(),t,U(a),U(b),optimize=True)
 assert abs(z.imag).max()<2e-10,(a,b,J,abs(z.imag).max())
 c=z.real.copy();q=c.reshape(len(c),-1)
 assert np.max(abs(q@q.T-np.eye(len(q))))<1.e-9
 c[abs(c)<2e-12]=0.
 return c
@cache
def mon(l,p):
 return tuple(combinations_with_replacement(range(2*l+1),p))
@cache
def counts(s):return count(s)
@cache
def shell(l,p,J):
 if p==1:
  assert l==J
  return np.eye(2*l+1)[None,:,:]
 # Coupling another oscillator to the symmetric (p-1) sector. Creation acts by sqrt(n_m+1).
 L=2*l+1;d=2*J+1;ms=mon(l,p);ix={v:i for i,v in enumerate(ms)};prev=mon(l,p-1)
 A=[];dim=counts((l,)*p)[J]
 for k,m in enumerate(counts((l,)*(p-1))):
  if m==0 or not abs(k-l)<=J<=k+l:continue
  T=cg(k,l,J);B=shell(l,p-1,k)
  r=np.zeros((m,d,len(ms)))
  for a in range(L):
   j=[ix[tuple(sorted(s+(a,)))] for s in prev]
   fac=np.sqrt([s.count(a)+1 for s in prev])
   r[:,:,j]+=(T[:,:,a]@B)*fac
  A.extend(r)
 A=np.array(A)
 q,t,piv=qr(A[:,0].T,pivoting=True,mode='economic')
 assert (abs(t.diagonal())>1.e-8).sum()==dim,(l,p,J,dim,t.diagonal())
 C=np.linalg.inv(t[:dim,:dim]).T@A[piv[:dim]].reshape(dim,-1);C=C.reshape(dim,d,-1)
 Y=C.reshape(dim*d,-1)
 assert abs(Y@Y.T-np.eye(len(Y))).max()<2.e-8
 return C
def coeff(A):
 return [(np.where(abs(r)>1e-11)[0],r[abs(r)>1e-11]) for r in A]
@cache
def cgs(a,b,j):
 return [list(zip(*np.nonzero(x),x[np.nonzero(x)])) for x in cg(a,b,j)]
@cache
def split(s):
 # Couple the highest shell to the other distinct shells.
 k=s.index(s[-1])
 return s[:k],s[k:]
class Plan:
 def __init__(self,J,par,K):
  self.J=J;self.K=K;self.par=par;self.key=str(J)+str(par)
  self.lookup={():0};self.mons=[(0,0,0,0)];self.joins={};self.ops=[]
  self.zero=[self.hm((0,)*p) for p in range(K+1)]
  entries=[]
  for s in multis(K):
   if (sum(s)+J)%2 or sum(s)+len(s)+(len(s)+par)%2>K:continue
   c=counts(s)
   if J>=len(c) or c[J]==0:continue
   ids=self.build(s,J)
   for p in range((len(s)+par)%2,K-sum(s)-len(s)+1,2):
    for b in ids:entries.append((sum(s)+len(s)+p,p,b,s))
  entries.sort()
  self.modes=[(0,)*r[1]+r[3] for r in entries]
  self.cost=np.array([r[0] for r in entries],np.int32)
  self.mon=np.array(self.mons,dtype=np.int32)
  def pos(i):return i if i>=0 else len(self.mon)-1-i
  def ind(r):return [pos(r[2]),self.zero[r[1]]]
  self.factors=np.array([ind(r) for r in entries],np.int32)
  self.ptr=np.r_[0,np.cumsum([len(r) for r in self.ops])].astype(np.int32)
  self.index=np.array([(pos(i),pos(k)) for op in self.ops for i,k,c in op],np.int32).reshape(-1,2)
  self.val=np.array([v for op in self.ops for i,k,v in op],np.float64)
  self.n=len(entries)
  self.nt=len(self.mon)+len(self.ops)
  self.nv=len(self.val)
  self.args=[self.mon,self.ptr,self.index,self.val,self.factors]
 def hm(self,s):
  if s not in self.lookup:
   i=s[-1];n=s.count(i);b=self.hm(s[:-1]);c=self.hm(s[:-2]) if n>1 else 0
   self.lookup[s]=len(self.mons);self.mons.append((i,b,c,n))
  return self.lookup[s]
 def build(self,s,J):
  if not s:return [0]
  if (s,J) in self.joins:return self.joins[s,J]
  ids=[];a,b=split(s)
  if not a:
   l=s[0];p=len(s)
   m=[self.hm(tuple(l*l+k for k in u)) for u in mon(l,p)]
   for A in shell(l,p,J):
    ids.append(-1-len(self.ops))
    self.ops.extend([[(m[k],0,v) for k,v in zip(ix,vs)] for ix,vs in coeff(A)])
  else:
   for L,m in enumerate(counts(a)):
    if not m:continue
    for R,n in enumerate(counts(b)):
     if not n or not abs(L-R)<=J<=L+R:continue
     for i in self.build(a,L):
      for j in self.build(b,R):
       ids.append(-1-len(self.ops))
       self.ops.extend([[(i-u,j-v,q) for u,v,q in row] for row in cgs(L,R,J)])
  assert len(ids)==counts(s)[J],(s,J,len(ids),counts(s)[J])
  self.joins[s,J]=ids
  return ids
if __name__=='__main__':
 import sys,time
 t=time.time()
 for j in range(6):
  for p in [0,1]:
   g=Plan(j,p,int(sys.argv[1]));print(j,p,g.n,g.nt,g.nv,round(time.time()-t,2))
