"""Finite-width contractions and the original fold-wise Ritz solvers (S6).

The same held-out fold supplies energies and insertions. In each jackknife
replicate one block is removed before solving. See docs/data.md.
"""
import numpy as np
from scipy.linalg import eigh

def basis(m,k,K,D):
 J,r=map(int,k)
 return [(a,p) for a,t in enumerate(m['channels'][str(J)]) if 2*sum(t)+len(t)+(r^(len(t)%2))<=K for p in range(r^(len(t)%2),D+1-len(t),2)]
def matrix(m,U,P,J,a,b=None):
 # Entries of H are already at the fixed pilot Hamiltonian. V = dH/dm.
 pair=np.array(m['pairs']); n=len(m['channels'][str(J)])
 ij=np.zeros((n,n),int)-1
 t,x,y=pair.T; p=t==J
 ij[x[p],y[p]]=ij[y[p],x[p]]=np.flatnonzero(p)
 trans=b is not None
 if not trans:b=a
 X,u=np.array(a).T;Y,v=np.array(b).T
 i=ij[X[:,None],Y]
 assert (i>=0).all()
 length=np.array(m['mask'])[i];offset=np.cumsum(m['mask'])[i]-length
 tot=u[:,None]+v+int(trans)
 assert (tot//2<length).all()
 beta=np.r_[m['beta'],0.,0.]
 out=np.zeros((len(U),1 if trans else 3,len(u),len(v)))
 for l in range(0,tot.max()+1):
  s,h=np.where((tot>=l)&((tot-l)%2==0))
  if not trans:
   z,d=P[:,u[s],v[h],l]
  else:
   z=P[0,u[s],v[h],l+1]*beta[l+1]
   if l:z+=P[0,u[s],v[h],l-1]*beta[l]
   d=np.zeros_like(z)
  w=(z!=0)|(d!=0)
  s,h,z,d=[x[w] for x in (s,h,z,d)]
  # Bound transient memory.
  for k in range(0,len(z),1500):
   sl=slice(k,k+1500);r,c=s[sl],h[sl]
   xx=U[:,:out.shape[1],offset[r,c]+l//2]
   out[:,:,r,c]+=xx*z[sl]
   if not trans:out[:,1,r,c]+=xx[:,0]*d[sl]
 if trans:return out[:,0]
 return out
def ritz(H,N,d):
 try:return eigh(H,N,subset_by_index=(0,d-1),check_finite=False)
 except np.linalg.LinAlgError:
  shift=H[0,0]/N[0,0]-1
  n=len(H);w,V=eigh(N,H-shift*N,subset_by_index=(n-d,n-1),check_finite=False)
  assert w.min()>0
  return shift+1/w[::-1],V[:,::-1]/np.sqrt(w[::-1])
def fold(a,nf):
 return a.reshape(nf,-1,*a.shape[1:]).sum(1)
def evals(B,Z,nf,ts,cv=True):
 n=len(next(iter(B.values())));step=n//nf
 Q=dict(B)
 if Z is not None:Q['z']=Z
 G={k:fold(v,nf) for k,v in Q.items()}
 S={k:v.sum(0) for k,v in G.items()}
 res=[]
 for delete,dt in enumerate(ts,-1):
  total=S if delete<0 else {k:s-Q[k][delete] for k,s in S.items()}
  scores=[]
  for f in range(nf if cv else 1):
   test=({k:a[f] if delete<0 or delete//step!=f else a[f]-Q[k][delete] for k,a in G.items()} if cv else total)
   e=[];vs={}
   for k in B:
    N,H,V=total[k]-test[k] if cv else total[k]
    d={'00':3,'01':2,'11':2,'20':3,'10':2,'21':2}[k]
    _,v=ritz(H+dt*V,N,d)
    L,J,W=test[k]
    Gv=v.T@L@v
    if np.any(Gv.diagonal()<=0):raise ValueError((k,delete,f,Gv))
    v/=np.sqrt(Gv.diagonal())
    vs[k]=v
    e.extend((v.T@(J+dt*W)@v).diagonal())
   if Z is not None:
    x,y=vs['00'][:,0],vs['00'][:,1];s=vs['01'][:,0]
    L,_,V=test['00'];D=test['01'][2];A=test['z']
    # Orthogonalize the held-out epsilon to the vacuum for the inserted operators.
    raw=x@V@y; ov=x@L@y; q=y-x*ov; q=q/np.sqrt(q@L@q)
    h=x@V@q
    if h<0:q=-q;h=-h
    den=x@A@s
    a=q@A@s/den;b=(s@D@s-x@V@x)/h;c=(q@V@q-x@V@x)/h
    # Repeat with original Ritz vectors and explicitly center V.
    w0=raw-ov*(x@V@x)
    e.extend([a,b,c,a-b,abs(ov),np.sign(w0)*(y@A@s)/den,(s@D@s-x@V@x)/abs(w0),(y@V@y-x@V@x)/abs(w0),abs(den),h])
   scores.append(e)
  res.append(np.mean(scores,axis=0))
 return np.array(res)


def sector(meta,Y,P,key,k,d):
    J,r=map(int,key)
    desc=[(j,p) for j,t in enumerate(meta['channels'][str(J)])
          if 2*sum(t)+len(t)+(r^len(t)%2)<=k
          for p in range(r^len(t)%2,d-len(t)+1,2)]
    pairs={tuple(s):n for n,s in enumerate(meta['pairs'])}
    ids,pp=map(np.array,zip(*desc))
    idx=np.array([[pairs[J,min(a,b),max(a,b)] for b in ids] for a in ids])
    parity=(pp[:,None]+pp[None,:])%2
    assert np.all((pp[:,None]+pp[None,:])//2<np.array(meta['mask'])[idx])
    A=np.zeros((len(Y),3,len(ids),len(ids)))
    for t in range(11):
        Q,D=P[:,pp[:,None],pp[None,:],2*t+parity]
        rows,cols=np.where((Q!=0)|(D!=0))
        y=Y[:,:,idx[rows,cols],t]
        A[:,:,rows,cols]+=y*Q[rows,cols]
        A[:,1,rows,cols]+=y[:,0]*D[rows,cols]
    np.testing.assert_allclose(A,A.transpose(0,1,3,2),atol=1e-10)
    return A
def solve(A,nev,folds,dm=0.):
    n=len(A); assert n%folds==0
    step=n//folds
    groups=A.reshape(folds,step,*A.shape[1:]).sum(1)
    total=groups.sum(0)
    cond=[1.,1.,1.]
    def run(train,test):
        nt,ht,vt=train
        nrm=np.sqrt(np.diag(nt));b=nt/np.outer(nrm,nrm)
        den,vec=eigh(ht+dm*vt,nt,subset_by_index=[0,nev-1],check_finite=False)
        n,h,v=test
        gram=vec.T@n@vec;dv=np.diag(gram)
        assert dv.min()>0.
        e=np.diag(vec.T@(h+dm*v)@vec)/dv
        assert np.all(np.diff(e)>0.),(e,den)
        cross=gram/np.sqrt(np.outer(dv,dv))
        return e, np.array([eigh(b,eigvals_only=True,subset_by_index=[0,0],check_finite=False)[0],dv.min()*(folds-1),1.-abs(cross-np.eye(nev)).max()])
    base=[run(total-g,g) for g in groups]
    means=np.array([q[0] for q in base]);cond=np.min([q[1] for q in base],axis=0)
    output=np.zeros((n+1,nev));output[0]=means.mean(0)
    for j in range(n):
        f=j//step;num=[]
        for t,g in enumerate(groups):
            T=g if t!=f else g-A[j]
            e,q=run(total-A[j]-T,T)
            num.append(e)
            cond=np.minimum(cond,q)
        output[j+1]=np.mean(num,axis=0)
    pooled=eigh(total[1]+dm*total[2],total[0],subset_by_index=[0,nev-1],check_finite=False,eigvals_only=True)
    return output.T,pooled,cond
