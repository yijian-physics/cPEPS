"""Differentiate conditional matrices twice in the eight active coordinates.
Only block means are retained. All source-relaxation terms are applied later.
"""
from refine import *
def jets(c,B,t,sl,o=192,full=False):
 W,q,h,C,M,P,co,si=c.basis(t,o,7,sl)
 n=len(W)
 E,n2,n4,n41,n42=c.arr['etc'][sl].T
 A=np.c_[np.ones(n),E,n41*c.g/24,n42*c.g/24+.5*c.d,q,h,C.reshape(n,-1),
      n2,n4,n41,n42,c.arr['shell'][sl],c.arr['O'][sl].reshape(n,-1)]
 # A columns 0:15, 15:111 Stein fields, 111:115 scalar inserts, 115:119 powers,119:139 composite
 k,_=c.params(t);ix=c.ix
 JJ=(np.eye(8)[:,ix[0]]*k[ix[1]]+np.eye(8)[:,ix[1]]*k[ix[0]])
 Q=c.arr['q'][sl]
 D=np.concatenate([Q@JJ.T,c.arr['h'][sl],c.arr['C'][sl].reshape(n,-1,8)],1)
 def pack(F):
  X=(F[0]@M)
  N=X[0]
  H=F[1]@M[0]+F[2]@M[1]+F[3]@M[2]+c.g/(24*c.area)*X[4]+X[5]
  H+=np.sum(F[4:11]*P,axis=0)@M[0]+np.sum(F[11:15]*P[:4],axis=0)@M[6]
  ft=np.sum(F[15:111].reshape(24,4,o)*P[:4],axis=1)
  x=assemble(ft@co,ft@si)
  mat=np.stack([N,H,X[2],X[4],F[111]@M[0]+X[2],X[2],*(F[115:119]@M[0]),
    F[112]@M[0]+F[113]@M[1]+F[114]@M[2]+X[4]/c.area,*np.einsum('cko,koq->cq',F[119:].reshape(4,5,o),M[:5])])
  return (mat.reshape(15,7,7)-(x@B.reshape(len(B),-1)).reshape(15,7,7))/n
 A=A.T.copy();F=A@W
 D=D.transpose(2,1,0).copy()
 J=c.arr['S'][sl].transpose(2,0,1)@(-P[:5])
 JW=W*J
 M0=pack(F);M1=[]
 for i in range(8):
  v=A@JW[i];v[4:111]+=D[i]@W
  M1.append(pack(v))
 M1=np.stack(M1)
 M2=np.zeros((8,8,3,7,7))
 for z,(i,j) in enumerate(zip(*ix)):
  v=A@(JW[i]*J[j])
  v[4:111]+=D[i]@JW[j]+D[j]@JW[i]
  v[4:11]+=(1+(i==j))*(Q[:,:,z].T.copy()@W)
  M2[i,j]=M2[j,i]=pack(v)[[0,1,4]]
 a=jacobian(c,t)
 hessk=np.stack([(jacobian(c,t+d)-jacobian(c,t-d))/.02 for d in np.eye(8)*.01])
 g=np.einsum('ka,kmij->amij',a,M1,optimize=True)
 K=np.einsum('ka,lb,klmij->abmij',a,a,M2,optimize=True)+np.einsum('akb,kmij->abmij',hessk,M1[:,[0,1,4]],optimize=True)
 return M0,g,K
def response(M,G,K,dm,R,reg,alpha=1.):
 e,V=calc(M,dm)
 c=V[:,0];E=e[0];U=V[:,1:]
 G0=G[:,0];G1=G[:,1]+.5*dm*G[:,4];Gm=.5*G[:,4]
 X=G1-E*G0;v=X@c
 q=np.c_[v]
 Y=v@U
 f=v@c
 n=G0@c@c
 d=U@((Y/(E-e[1:])).T)
 H=c@(K[:,:,1]+.5*dm*K[:,:,2]-E*K[:,:,0])@c
 H+=2*Y@(Y/(E-e[1:])).T-np.outer(n,f)-np.outer(f,n)
 b=M[4]@c/2;m=b@c
 J=c@Gm@c+2*d.T@b-n*m
 l=np.arange(3)
 fac=(2*l+1)*np.sqrt(1+l*(l+1)/(4*R)**2)
 y=M[5:8]@c
 S=y@c/fac;D=-np.diff(S)
 z=(c@G[:,5:8]@c+2*d.T@y.T)/fac
 Dp=-np.diff(z,axis=1)
 XT=(Dp[:,1]-D[1]/D[0]*Dp[:,0])/D[0]
 Yp=-np.diff((2*y@U@((U.T@b)/(E-e[1:])))/fac)
 XM=(Yp[1]-D[1]/D[0]*Yp[0])/D[0]
 w,Z=np.linalg.eigh(H/np.sqrt(np.outer(reg,reg)))
 vq=Z/np.sqrt(reg[:,None])
 def slope(a):return XM-((XT@vq)*(J@vq)/(np.maximum(w,0)+a)).sum()
 return dict(energy=E,gradient=f,H=H,g_m=J,XT=XT,xm=XM,evals=w,s=np.array([slope(a) for a in [.25,1.,4.]]))
def calculate(pair,stage='d'):
 R,L=pair;c=get(R,L,stage);t0=time.process_time()
 f=load(fpath(R,L));t=np.array(f['center']);B=np.load(final/f'B{R}_{L}.npy')
 a=[jets(c,B,t,slice(j,j+256)) for j in range(0,c.n,256)]
 A,G,K=[np.stack(z) for z in zip(*a)]
 res=response(A.mean(0),G.mean(0),K.mean(0),f['matched_dm'],R,np.array(f['reg']))
 e,g,u,_=fast(c,B,t,f['matched_dm'],192)
 err=max(abs(res['energy']-e),np.max(abs(res['gradient']-g)))
 if err>1e-8:raise RuntimeError(err)
 np.savez_compressed(final/f'jet{R}_{L}.npz',A=A,G=G,K=K)
 print('jet',pair,err,'s',res['s'],'secs',time.process_time()-t0,flush=True)
if __name__=='__main__':
 R,L=2,12;c=get(R,L);B=train(c,initial(c));t=np.array(readpath(R,L)['center']);M,G,K=jets(c,B,t,slice(0,256))
 r,F,b=c.rows(t,sl=slice(0,256));a=correct(r,F,B)
 d=.004;r=response(M,G,K,d,R,regular(c))
 e,g,v,_=fast(c,B,t,d,192,sl=slice(0,256));H=hess(c,B,t,d,192,sl=slice(0,256))
 print('energy',r['energy']-e,'M',abs(M-a.mean(0)).max(),'g',abs(r['gradient']-g).max(),'H',abs(r['H']-H).max())
