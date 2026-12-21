import flat as ft,tkernels
from flat import *
lib=ct.CDLL(str(base/'tcalc.so'))
lib.trans.argtypes=[vp]+[ct.c_int]*5+[ct.c_double]*2+[vp]*5+[ct.c_int]
lib.trans.restype=None
lib.contract.argtypes=[vp]+[ct.c_int]*3+[vp]*4;lib.contract.restype=None
def pointers(*v):
 assert all(a.flags.c_contiguous for a in v)
 return [v.ctypes.data for v in v]
def initW(theta,n=18,cap=24):
 global m,N,K,avg,P,T,D,F,fidx,order,iq,K0,meta,cc
 m=ft.m;N=m.n
 ts,f,B,avg,index=tkernels.evaluate(m,theta,n)
 D=4*n+1;T=n
 k=cap
 a=axis(k);j=np.maximum(a[:,None],a);r=np.minimum(a[:,None],a)
 u=(j*(j+1)//2+r).ravel();order=np.argsort(u);iq=u[order].astype(np.int32)
 K=np.zeros((u.max()+1,D,D));K0=np.zeros(D);cc=0.
 def part(p):return slice(0,1) if p==1 else slice(1+(p-2)*n,1+(p-1)*n)
 for (p,q),v in B.items():
  if p==0:cc=v.sum()*m.area
  elif q==0:K0[part(p)]+=v[0,:,0]*m.area**.5
  else:
   h=min(len(v),len(K))
   K[:h,part(p),part(q)]+=v[:h]
 K+=K.transpose(0,2,1).copy()
 fidx=index[axis(m.W)[:,None],axis(m.W)].ravel()[m.order]
 F=f[fidx,0];meta=[]
 for i,t in enumerate(ts):
  w=min(m.W,int(np.sqrt(m.q[f[fidx,i]>0].max()*m.R**2/np.pi+1.e-6)))
  k=min(cap,5*w)
  M=((5*w+k+4)//4)*4
  ll=2*w+1;kk=2*k+1
  ix=m.ix[:ll,:ll].ravel().astype(np.int32)
  FF=f[fidx[ix],i]
  C=(FF**2)@(.5/m.a[ix])/m.area
  Y=Ygrid(M,kk)
  loc=np.arange((2*cap+1)**2).reshape(2*cap+1,-1)[:kk,:kk].ravel()
  meta.append((ll,M,kk,C,Y,FF,ix,loc))
def calc(x):
 b=len(x);L=len(order)
 C=np.zeros((L,b,D))
 C[:N,:,0]=(x*F).T if L==N else 0.
 if L!=N:C[np.arange(L).reshape(int(np.sqrt(L)),-1)[:2*m.W+1,:2*m.W+1].ravel(),:,0]=(x*F)[:,m.ix.ravel()].T
 else:C[:,:,0]=(x*F)[:,m.ix.ravel()].T
 for i,(l,M,k,c,Y,f,ix,o) in enumerate(meta):
  w=np.empty((b,4,k*k))
  lib.trans(blas.scipy_cblas_dgemm,b,N,l,M,k,m.area,c,*pointers(Y,f,ix,x,w),0)
  C[o,:,i+1::T]=w.transpose(2,0,1)
 R=C[order];S=np.empty_like(R)
 lib.contract(blas.scipy_cblas_dgemm,L,b,D,*pointers(iq,K,R,S))
 Z=np.empty_like(S);Z[order]=S
 a=.5*np.einsum('ibd,ibd->b',C,Z)+cc+C[0]@K0
 Z[0]+=K0
 del R,S,C
 g=Z[:,:,0].T.reshape(b,int(np.sqrt(L)),-1)[:,:49,:49].reshape(b,N)[:,m.order]*F
 for i,(l,M,k,c,Y,f,ix,o) in enumerate(meta):
  w=np.ascontiguousarray(Z[o,:,i+1::T].transpose(1,2,0))
  lib.trans(blas.scipy_cblas_dgemm,b,N,l,M,k,m.area,c,*pointers(Y,f,ix,x,w),1)
  g[:,ix]+=w.ravel()[:b*l*l].reshape(b,-1)/np.sqrt(m.area)
 return a,g*m.sa
