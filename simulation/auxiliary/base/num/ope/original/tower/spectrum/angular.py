"""Scalar traces of SO(3) covariants. Sparse Wick and directional derivative operators."""
import math, itertools
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from functools import lru_cache

def simplify(d):return {k:v for k,v in d.items() if abs(v)>1.e-12}
def prod(D,U,V,c=1):
 for ia,a in U.items():
  for ib,b in V.items():D[tuple(sorted(ia+ib))]+=a*b*c
def diff(D,l):
 return {j[:j.index(l)]+j[j.index(l)+1:]:v*j.count(l) for j,v in D.items() if l in j}
def shell(j):return range(j*j,(j+1)**2)
class Angular:
 def __init__(self,K,limit=3,jmax=4):
  self.limit=limit;self.jmax=jmax
  cubic=limit//10;limit=limit%10
  m=K.m;n=max((limit+1)**2,(jmax+1)**2,49 if cubic else 1)
  self.n=n
  A=m.area
  w=.5/K.a['B'][:n]
  wf=w*m.F[:n]
  lmax=(2*limit+1)**2
  Y=m.Y[:lmax]
  assert m.L>=2*limit
  C=((Y[:n,None]*Y[None,:n]).reshape(n*n,-1)*m.w)@Y.T
  C=C.reshape(n,n,-1)
  C[abs(C)<1e-12]=0
  np.testing.assert_allclose(C[:,:,0],np.eye(n)/np.sqrt(A),atol=1e-11)
  @lru_cache(None)
  def wick(t):
   if not t:return {():1.}
   i=t[0];u=t[1:]
   q=defaultdict(float)
   for k,v in wick(u).items():q[(i,)+k]+=v
   if u and i==u[0]:
    for k,v in wick(u[1:]).items():q[k]+=u.count(i)*w[i]*v
   return dict(q)
  def average(D):
   s=defaultdict(float)
   for ix,c in D.items():
    for k,v in wick(ix).items():s[k]+=c*v
   return simplify(s)
  scales=np.sqrt(1/(2*K.a['alpha'][:n]))
  self.channels={};self.levels={};self.pairs=[]
  self.polys=[]
  for J in range(jmax+1):
   fields=[(J,)] if J else [()]
   fields += [(l,h) for l in range(1,limit+1) for h in range(l,limit+1) if abs(l-h)<=J<=l+h and (l+h+J)%2==0]
   self.channels[J]=fields
   F=[]
   for ab in fields:
    U=[]
    for k in shell(J):
     if not ab:d={():1.}
     elif len(ab)==1:d={(k,):1.}
     else:
      l,h=ab;d=defaultdict(float)
      for i in shell(l):
       for j in shell(h):d[tuple(sorted((i,j)))]+=C[i,j,k]
      d=simplify(d)
      if l==h and J==0:d[()]=-sum(d[(i,i)]*scales[i]**2 for i in shell(l))
      norm=np.sqrt(sum(v*v*(1+(a==b)) for (a,b),v in [(k,v) for k,v in d.items() if k]))
      assert norm>1.e-10
      d={i:v/norm for i,v in d.items()}
     U.append(d)
    F.append(U)
   # Optional normal-ordered three-mode sources projected first onto an intermediate harmonic.
   triples=[(1,1,1),(1,1,2),(1,2,2),(2,2,2)][:cubic]
   for l,h,r in triples:
    if (J+l+h+r)%2:continue
    prev=[]
    for L in range(abs(l-h),l+h+1,2):
     if not abs(L-r)<=J<=L+r:continue
     full=[]
     for jm in shell(J):
      d=defaultdict(float)
      for i,j,k in itertools.product(shell(l),shell(h),shell(r)):
       d[tuple(sorted((i,j,k)))]+=C[i,j,L*L:(L+1)**2]@C[k,jm,L*L:(L+1)**2]
      full.append(simplify(d))
     def inner(U,V):
      return sum((6 if a==c else 2 if (a==b or b==c) else 1)*x*V[0].get((a,b,c),0.) for (a,b,c),x in U[0].items())
     for prevcol in prev:
      weight=inner(full,prevcol)
      for u,v in zip(full,prevcol):
       for a,b in v.items():u[a]=u.get(a,0.)-weight*b
     norm=np.sqrt(abs(inner(full,full)))
     if norm<1.e-11:continue
     full=[simplify({k:v/norm for k,v in u.items()}) for u in full]
     prev.append(full)
     U=[]
     for v in full:
      d=defaultdict(float,v)
      for (i,j,k),val in v.items():
       if i==j:d[(k,)]-=val*scales[i]**2
       if i==k:d[(j,)]-=val*scales[i]**2
       if j==k:d[(i,)]-=val*scales[j]**2
      U.append(simplify(d))
     fields.append((l,h,r));F.append(U)
   self.levels[J]=F
   for a in range(len(fields)):
    for b in range(a,len(fields)):
     pair=(J,a,b);self.pairs.append(pair)
     Nt=defaultdict(float);Gt=defaultdict(float)
     for p,q in zip(F[a],F[b]):
      prod(Nt,p,q,1/(2*J+1))
      for i in range(1,n):prod(Gt,diff(p,i),diff(q,i),.5*m.A[i]/(2*J+1))
     self.polys.append((average(Nt),average(Gt)))
  self.dim=len(self.pairs)
  graph={};items=defaultdict(list)
  def add(name,j,i,mon,c):
   if abs(c)>1.e-14:items[name].append((j,i,graph.setdefault(mon,len(graph)),c))
  # Store Hessian against Gaunt tensor, third and fourth gradients against products of harmonics.
  for j,(N,G) in enumerate(self.polys):
   for mon,z in G.items():add('G',j,0,mon,z)
   for mon,z in N.items():
    add('N',j,0,mon,z)
    for u,i in enumerate(mon):
     mu=mon[:u]+mon[u+1:]
     add('grad',j,i,mu,z)
     for v,h in enumerate(mu):
      mv=mu[:v]+mu[v+1:];zz=z*wf[i]*wf[h]
      if i==h:
       add('free',j,0,mv,.5*K.a['D'][i]*w[i]**2*z)
       add('lap',j,0,mv,zz)
      for k in np.flatnonzero(C[i,h]):add('two',j,k,mv,zz*C[i,h,k])
      for x,r in enumerate(mv):
       mx=mv[:x]+mv[x+1:];zzz=zz*wf[r]
       # Contract with f=F·mu+s/sqrt(area). Cubic pairs need external angular momenta up to six.
       add('s3',j,0,mx,zzz*C[i,h,r]/np.sqrt(A))
       if mx:
        c=C[i,h]@C[r].T
        for k in np.flatnonzero(abs(c)>1e-12):
         if k:
          add('three',j,0,tuple(sorted(mx+(k,))),zzz*c[k]*m.F[k])
        for y,t in enumerate(mx):add('four',j,0,mx[:y]+mx[y+1:],zzz*wf[t]*c[t])
  self.mons=list(graph);maxdegree=max(map(len,self.mons))
  self.powers=np.array([tuple(mon)+(0,)*(maxdegree-len(mon)) for mon in self.mons],int).T
  self.map={}
  for label,width in zip(['N','G','grad','free','lap','two','s3','three','four'],[1,1,n,1,1,lmax,1,1,1]):
   rec=np.array(items[label]).reshape(-1,4);j,i,u,v=rec.T
   a=coo_matrix((v,((j*width+i).astype(int),u.astype(int))),shape=(width*self.dim,len(graph))).tocsr()
   a.eliminate_zeros();self.map[label]=a
 def run(self,mu):
  x=mu[:,:self.n].copy();x[:,0]=1.
  y=x.T[self.powers[0]].copy()
  for v in self.powers[1:]:y*=x.T[v]
  out={}
  for name,A in self.map.items():
   z=(A@y).T
   if name in ['grad','two']:z=z.reshape(len(x),self.dim,-1)
   out[name]=z
  return out
