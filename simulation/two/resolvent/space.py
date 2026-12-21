"""Realize the oscillator-energy ansatz by deterministic low-rank linear algebra."""
from common import *
from approx import om
def powers(t,L,d,N):
 e=np.geomspace(d*.5,d*om(L),1000)
 A=np.exp(-np.outer(e-.5*d,t))*e[:,None]
 Y=(.5*d/e[:,None])**np.arange(1,N+1)*e[:,None]
 C=np.linalg.lstsq(A,Y,rcond=1.e-14)[0]
 return C
def indexing(n=4,P=4,D=10,nq=None):
 if nq is None:nq=n*2
 labels=[(3,i,0,0,0,0) for i in range(nq)]
 for v in [0,-.5]:
  for d in range(4,D+1,2):
    for k in range(1,n+1):labels.append((1,d,v,0,0,k))
  for p in range(2,P+1):
   for rho in (0,1,2):
    for k in range(1,n+1):labels.append((2,p,v,rho,0,k))
 return labels
def rule(L,r):
 return np.sort(np.load(out/f'quad{L}_{r}.npz')['t'])
def form(m,n=4,P=4,D=10,R=18,full=16,cut=24,nq=None):
 labels=indexing(n,P,D,nq)
 nq=len([i for i in labels if i[0]==3]);S=qmat(nq,m=m)
 s=[];V=[];uv=[]
 def add(t,L,v,deg,w0,kind=None,rho=0,cc=None):
    a=dict(kind='local' if kind is None else 'pair',t=float(t),L=L,power=v,deg=deg)
    if kind:a.update(K=L,ka=-1,s=float(t*rho))
    s.append(a);c=np.zeros(len(labels))
    if cc is not None:
     start=labels.index((1 if kind is None else 2,deg,v,rho,0,1))
     c[start:start+n]=cc
    V.append(c);uv.append(w0)
 t=rule(72,full);c=powers(t,72,4,1)[:,0]*58/48
 for j,z in enumerate(t):
    L=wavenumber2(z,shell(m)[1],72,cut)
    # Extend only the first-order quartic to the remaining multiplets.
    if L>36:
        add(z,L,0,4,c[j]); add(z,36,0,4,-c[j])
 t=rule(36,R)
 coeffs={d:powers(t,36,d,n) for d in range(4,max(2*P+2,D)+1)}
 for j,z in enumerate(t):
    L=wavenumber2(z,shell(m)[1],36,cut)
    for v in [0,-.5]:
     for d in range(4,D+1,2):add(z,L,v,d,0.,cc=coeffs[d][j])
     for p in range(2,P+1):
       for rho in (0,1,2):add(z,L,v,p,0.,'pair',rho,coeffs[2*p+rho][j])
 Q=np.vstack([np.pad(S,((0,0),(0,len(labels)-nq))),V])
 f=np.r_[np.zeros(73),uv]
 return s,Q,f,labels
def physical():
 return Extended(300,72,dict(R=3.,physical_r=.32515080056693885))
