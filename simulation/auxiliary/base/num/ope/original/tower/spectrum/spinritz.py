"""SO(3) and Z2 resolved spectral matrices. Exact physical polynomial contractions."""
from init import *
from scipy.special import logsumexp
from functools import lru_cache
def trig(sig,var,omega,odd1,odd2,p,u):
 w=omega*(np.arange(p)+.5*odd1)[:,None]
 v=omega*(np.arange(p)+.5*odd2)[None,:]
 # Two Fourier terms cos((w-v)s+d1-d2) and cos((w+v)s+d1+d2).
 F=[]
 for sign in [-1,1]:
  k=w+sign*v;d=-(odd1+sign*odd2)*np.pi/2
  z=sig*u[:,None,None]+1j*var*k
  cf=.5*np.exp(1j*(k*(sig*u[:,None,None])+d)-.5*var*k*k)
  F.append([cf,z*cf,(z*z+var)*cf,(z*z*z+3*var*z)*cf,(z**4+6*var*z*z+3*var**2)*cf,
            -.5*sign*w*v*cf,-.25j*k*cf])
 return (np.array(F[0])+np.array(F[1])).real.reshape(7,len(u),-1)
class Matrix:
 def __init__(self,i,t,dm,z,order=192,p=7,limit=3,st=None):
  self.i=i
  self.t=np.array(t);self.dm=dm
  self.o=order;self.p=p
  L=round(.12*i) if st is None else int(st['model']['L'])
  self.c=Nested(i/100,L,z[:1],st=anchor(i) if st is None else st,batch=1,expanded=False)
  c=self.c;K=c.K;self.K=K
  self.a=Angular(K,limit)
  self.coeff=c.params(self.t)[0]
  self.P,self.lw=c.quad(order,p)[:2]
  self.groups={}
  for j,(J,a,b) in enumerate(self.a.pairs):
   a1,a2=[len(self.a.channels[J][x])%2 for x in (a,b)]
   self.groups.setdefault((a1,a2),[]).append(j)
  self.trig={(x,y):trig(c.sig,c.var,c.p,x,y,p,self.P[1]) for x in range(2) for y in range(2)}
 def prepare(self,z):
  K=self.K;c=self.c;m=K.m;A=m.area;area=A
  x,f,mu,etc,shell,p2,p3=K.prepare(z)
  n=len(z)
  S=np.zeros((2*n,5));ref=np.zeros_like(S)
  h=np.zeros((2*n,4,m.n));k=self.coeff
  # Contract gradients of the layer action at fixed physical displacement.
  g0=np.zeros_like(f);g1=np.zeros_like(f)
  for j,v in enumerate(m.directions):
   y=f[:,0]*v[0]+f[:,1]*v[1];yy=y*y
   sc=1/(6*m.beta**4);ab=v@K.b;rv=v@K.r;d=K.c[j]
   u0=sc*y*(yy-3*d);u1=3*sc*ab*(yy-d)
   s=np.empty_like(S)
   s[:,0]=(sc/4)*(yy*(yy-6*d)@K.W)
   s[:,1]=ab*(u0@K.W);s[:,2]=.5*ab*(u1@K.W)
   s[:,3]=sc*ab**3*(x[:,0,0]*v[0]+x[:,1,0]*v[1])*np.sqrt(area)
   s[:,4]=.25*sc*ab**4*area
   S+=k[j]*s;ref+=K.k[j]*s
   g0+=u0[:,None]*((v*k[j])[None,:,None]);g1+=u1[:,None]*((v*k[j])[None,:,None])
   h[:,2]+=k[j]*3*sc*ab**2*(x[:,0]*v[0]+x[:,1]*v[1])*rv
   h[:,3,0]+=k[j]*sc*ab**3*np.sqrt(area)*rv[0]
  for j,u in enumerate([g0,g1]):
   h[:,j]=(K.sf.from_grid(u*K.W)*K.r).sum(1)
  for j,(a,b) in enumerate(m.quadratic_pairs,5):
   sc=k[j]*(.5 if a==b else 1.)/m.beta**2
   S[:,0]+=sc*(x[:,a]*x[:,b]).sum(1)
   S[:,1]+=sc*(x[:,a,0]*K.shift[b]+x[:,b,0]*K.shift[a])
   S[:,2]+=sc*K.shift[a]*K.shift[b]
   h[:,0]+=sc*(x[:,a]*K.r[b]+x[:,b]*K.r[a])
   h[:,1,0]+=sc*(K.shift[a]*K.r[b,0]+K.shift[b]*K.r[a,0])
  sc=k[8:]@rat.filters(c.R,m)/m.beta**2
  v=rat.vbar
  xmix=x[:,0]*v[0]+x[:,1]*v[1]
  S[:,0]+=.5*(xmix**2)@sc
  h[:,0]+=xmix*(sc*(v@K.r))
  grad=h[:n]+h[n:]
  q=rat.core.estimator.dot4(h[:n],h[n:],m.A)*.5
  return (mu,etc,p2,p3,S[:n]+S[n:],ref[:n]+ref[n:],grad,q)
 def factors(self,z):
  c=self.c;K=self.K;m=K.m
  mu,etc,p2,p3,S,ref,h,q=self.prepare(z)
  E,n2,n4,n41,n42=etc.T
  P=self.P
  W=np.exp(self.lw-S@P[:5]-logsumexp(self.lw-ref@P[:5],axis=1)[:,None])
  n=self.a.n;A=m.area;root=np.sqrt(A);g=c.g;G=g/24
  w=.5/K.a['B'];kv=K.kvar;D=K.a['D'];F=m.F;alpha=K.a['alpha']
  r=m.p.r+self.dm
  cv=K.a['cs']-c.var/A
  T=kv@(F*F)
  M=self.a.run(mu);N=M['N'];dN=M['grad']
  def dot(v):return np.einsum('bai,bi->ba',dN,v[:,:n])
  l=M['two'].shape[-1]
  def d2(v):return np.einsum('bai,bi->ba',M['two'],v[:,:l])
  # Conditional Gaussian noise derivatives of free and normal ordered potential terms.
  mass0=.5*n2[:,None]*N+dot(mu*(w*F**2))+.5*M['lap']
  e0=(E+.5*self.dm*n2)[:,None]*N+M['G']+M['free']
  e0+=dot(mu*(D*w)+w*F*((r+g*.5*cv)*mu*F+g/6*p3))
  e0+=.5*(r+g*.5*cv)*M['lap']+g*.25*d2(p2)+g/6*M['three']+G*M['four']
  e1=G*n41[:,None]*N+g/(2*root)*(dot(w*F*p2)+d2(mu*F))+g/6*M['s3']
  e2=(.5*(c.d+self.dm)+G*n42)[:,None]*N+g/(2*A)*(dot(mu*w*F**2)+.5*M['lap'])
  # Force term on nonzero harmonics and baseline scalar weak action energy.
  v=-.25*np.einsum('bai,bti->bat',dN,(h[:,:,:n]*m.A[:n]))
  # Analytic control subtraction. Differentiating the angular norm is essential.
  hsum=h/(2*alpha);hsum[:,0]+=mu;hsum[:,:,0]=0
  def control(vec,trace):
   C=np.einsum('bi,bti->bt',vec,hsum)
   C[:,0]-=trace
   return C,dot(kv*vec)
  C0,Y0=control(mu*F**2,T);C1,Y1=control(p2*F,0)
  C2,Y2=control(p3*F,3*T/A*(n2-A*cv))
  C3,Y3=control(mu*D,kv@D)
  b=.5*r+G*(6*cv+3*T/A)
  ctr=np.stack([b*C0+G*C2+.5*C3,4*G/root*C1,6*G/A*C0,.5*C0],axis=1)
  dctr=np.stack([b*Y0+G*Y2+.5*Y3,4*G/root*Y1,6*G/A*Y0,.5*Y0],axis=1)
  if getattr(self,"cv",False):self.aux=(mu,h,M)
  if getattr(self,"retain",False):self.kept=(W.copy(),ctr)
  return W,N,e0,e1,e2,mass0,q,h[:,:,0],v,ctr,dctr
 def integrate(self,z):
  # Average matrices over a block of rows. Axis 0 = parity (+,-).
  W,N,e0,e1,e2,mass0,q,h0,V,ctr,dctr=self.factors(z)
  P=self.P;p=self.p;G=self.c.g/24/self.c.area
  W/=len(z)
  nwt=N.T@W
  def proj(t):return (t.T@W)
  ewt=proj(e0)+N.T@(W*(q@P))
  for k in range(4):ewt+=proj(V[:,:,k])*P[k]
  hp=N.T@(W*(h0@P[:4]))
  ctrl=np.stack([proj(dctr[:,l])-N.T@(W*(ctr[:,l]@P[:4])) for l in range(4)])
  f=np.stack([nwt,ewt,proj(e1),proj(e2),hp,proj(mass0),*ctrl])
  out=np.zeros((2,5,self.a.dim,p*p))
  for (u,v),idx in self.groups.items():
   for parity in range(2):
    M=self.trig[parity^u,parity^v]
    a,b,d,e,h,t,cf,c1,c2,cm=f[:,idx]
    overlap=a@M[0]
    raw=b@M[0]+d@M[1]+e@M[2]+a@(G*M[4]+M[5])+h@M[6]
    bare_mass=t@M[0]+.5*a@M[2]
    corr=cf@M[0]+c1@M[1]+c2@M[2]
    out[parity][:,idx]=np.stack([overlap,raw,raw+corr,bare_mass,bare_mass+cm@M[0]])
  return out.reshape(2,5,-1,p,p)
def blocks(i,tag,which='common',limit=3,step=256):
 z=check(tag);state=source(i,which)
 dm=state['dm'];t=state['t'];tic=time.process_time()
 spec=Matrix(i,t,dm,z,limit=limit)
 path0=path/(which+'_'+tag)
 np.testing.assert_allclose(spec.c.params(spec.t)[1],state['theta'],atol=1e-11)
 print(tag,spec.c.m0+dm,'raw',z.shape,len(spec.a.pairs),flush=True)
 arr=[];start=None
 for j in range(0,len(z),step):
  mat=spec.integrate(z[j:j+step]);arr.append(mat)
  if not j:
   sn=Matrix(i,t,dm,z,order=256,limit=limit)
   err=float(abs(sn.integrate(z[:step])-mat).max())
   print(tag,'GH',err,'sec',time.process_time()-tic,flush=True)
   del sn
  if j%(step*16)==0:print('step',tag,j,time.process_time()-tic,flush=True)
 out=np.stack(arr)
 meta=dict(p=spec.p,frequency=spec.c.p,L=spec.c.L,R=i/100,dm=dm,m=spec.c.m0+dm,t=t,theta=state['theta'],src=state['src'],which=which,tag=tag,step=step,limit=limit,gh=err,cpu=time.process_time()-tic,channels=spec.a.channels,pairs=spec.a.pairs)
 np.savez_compressed(str(path0)+'.npz',mat=out)
 write(str(path0)+'.json',meta)
 print(tag,'done',out.shape,meta['cpu'],flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  branch,tag=arg.split('_')
  blocks(int(tag[1:]),tag,branch,limit=int(os.environ.get('LMAX',3)))
