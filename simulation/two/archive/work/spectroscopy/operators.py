from vacuum import *
from tilt import rotate
lib=ct.CDLL(str(root/'_power.so'))
lib.angular.argtypes=[ct.c_int]*4+[ct.c_void_p]*9
lib.angular.restype=None
lib.local.argtypes=[ct.c_int]*6+[ct.c_double]*2+[ct.c_void_p]*6
lib.local.restype=None
# Power d, total degree cap, K, radial expansion
stages=[(11,6,0),(15,8,0),(19,8,0),(21,10,0),(23,10,0),(23,10,1),(23,10,2)]
keys=['00','01','11','20','10','21','30','31']
eref={150:-.546,200:-.85765,250:-1.2843,300:-1.817}
class Basis:
 Ktop=23
 localmax=3
 def __init__(self,i):
    self.i=i;self.v=Vacuum(i);m=self.m=self.v.m
    d=np.load(root/f'inputs/angular{self.Ktop}.npz')
    self.nt,self.nc=map(int,d['shape'][::-1])
    self.tab=[np.ascontiguousarray(d[k]) for k in ('mon','ptr','ind','v')]
    self.L=L=int(m.R*6);self.N=N=(L+1)**2
    self.sz=1/np.sqrt(2*m.a[:N]);self.sz[0]=np.sqrt(.73*m.R)
    self.lap=m.A[:N]/(self.sz**2)
    self.info={};self.ch={}
    for j,rows in json.loads(str(d['ch'])).items():
        meta=[]
        for a,p in rows:
            # Individual high-shell pairs are added only with the radial expansion.
            b=sum(a)*2+len(a)
            meta.append((len(a),min(22,b) if b>23 and len(a)==2 else b,1 if b>23 and len(a)==2 else 0,p))
        self.ch[int(j)]=meta
    self.terms=[]
    # scale, max l/R, exponent of 2 omega, lowest l, degree, stage of addition
    for t,l,p,lo,D,grade in [(0.,6,0.,1,4,1),(.16,5,0.,1,5,1),(.43,4,0.,1,6,1),(1.,3.,0.,1,6,1),
          (.045,6,0.,1,5,2),(.28,5,0.,1,6,2),(.67,3.5,0.,1,6,2),(.09,6,-1,1,5,2),(.32,4,.5,1,5,2),(.09,5,0.,2,5,2),(.4,4,0.,2,5,2)]:
        K=min(L,int(np.ceil(l*m.R)));n=(K+1)**2
        g=(K*D+self.localmax+2)//4
        f=np.exp(-t*(m.w[:n]-.5))*m.b.F[:n]*(2*m.w[:n])**p;f[:lo*lo]=0
        c=np.sum(f*f*.5/m.a[:n])/m.area;f/=np.sqrt(c)
        pol,wt=grid(m.R,g,max(K,self.localmax))
        d=np.sum(m.A[:n]*f*f)/m.area
        self.terms.append(((K,g,self.localmax,D,1.,float(d)),(pol,wt,f)))
        for J in range(4):
            for r in range(2,D+1):
                if r==2 and (J==0 or (K<=9 and J<3)):continue
                self.ch[J].append((r,0,grade,(len(self.terms)-1,r)))
    for key in keys:
        j,s=map(int,key)
        ij=[]
        for k,(r,b,grade,idx) in enumerate(self.ch[j]):
            p0=(r+s)%2
            # Keep a modest angular cutoff in spin three to control high-degree noise.
            for p in range(p0,11-r,2):
                if grade>0 and (p>4 or p+r>8):continue
                ij.append((k,p,b+p0,r+p,grade))
        z=np.asarray(ij)
        self.info[key]=z
    self.ids={key:[np.flatnonzero((v[:,2]<=K)&(v[:,3]<=D)&(v[:,4]<=r)) for K,D,r in stages] for key,v in self.info.items()}
 def spatial(self,x,h):
    x=np.ascontiguousarray(x);h=np.ascontiguousarray(h)
    B,N=x.shape;assert N==self.N
    f=np.empty((B,self.nc));df=np.empty_like(f)
    fields=self.tab+[x/self.sz,h/self.sz,self.lap,f,df]
    lib.angular(B,N,self.nt,self.nc,*[a.ctypes.data for a in fields])
    loc=[]
    for args,par in self.terms:
        q=np.empty((B,args[3]-1,2,(self.localmax+1)**2))
        fields=[*par,x,h,q]
        lib.local(B,N,*args,*[a.ctypes.data for a in fields])
        loc.append(q)
    return f,df,loc
 def variable(self,x,h):
    return x[:,0]/self.sz[0],h[:,0]/self.sz[0],self.lap[0]
 def extra(self,x,h,loc):
    return []
 def values(self,x,h,e,which=keys):
    B=len(x);f,df,loc=self.spatial(x,h)
    z,a,metric=self.variable(x,h);extra=self.extra(x,h,loc)
    u=[np.ones(B),z];v=[np.zeros(B),a]
    for k in range(2,getattr(self,"maxdegree",10)+1):
        q=np.sqrt(k-1)
        v.append((a*u[-1]+z*v[-1]-q*(v[-2]+metric*u[-2]))/np.sqrt(k))
        u.append((z*u[-1]-q*u[-2])/np.sqrt(k))
    U,V=np.array(u).T,np.array(v).T
    for key in which:
        j=int(key[0]);n=2*j+1
        vals=[];acts=[]
        for r,b,grade,idx in self.ch[j]:
            if isinstance(idx,int):
                vals.append(f[:,idx:idx+n]);acts.append(df[:,idx:idx+n])
            elif len(idx)==1:
                zz=extra[idx[0]];vals.append(zz[0]);acts.append(zz[1])
            else:
                y,k=idx;vals.append(loc[y][:,k-2,0,j*j:(j+1)**2]);acts.append(loc[y][:,k-2,1,j*j:(j+1)**2])
        Q=np.stack(vals,2);R=np.stack(acts,2)
        k,p=self.info[key][:,:2].T
        F=Q[:,:,k]*U[:,None,p];L=R[:,:,k]*U[:,None,p]+Q[:,:,k]*V[:,None,p]
        yield key,np.ascontiguousarray(F),np.ascontiguousarray(L+(e-eref[self.i])[:,None,None]*F)
def check(i):
    m=Basis(i);rng=np.random.default_rng(80110+i)
    print('dim',i,[[key,*map(len,m.ids[key])] for key in keys],flush=True)
    x=rng.normal(size=(2,m.N))*m.sz;h=rng.normal(size=x.shape)
    rot=lambda y:rotate(y,m.L,.712)
    xx=np.stack((x[0],rot(x[0])));hh=np.stack((h[0],rot(h[0])))
    er=0.
    for key,F,D in m.values(xx,hh,np.ones(2)):
        l=int(key[0]);a=l*l
        for Y in (F,D):
            vv=np.vstack((np.zeros((a,Y.shape[2])),Y[0]))
            yp=np.column_stack([rotate(g.copy(),l,.712)[a:] for g in vv.T])
            er=max(er,np.max(abs(yp-Y[1])/(1+abs(yp))))
    print('rotation',i,er,flush=True);assert er<1e-8
    b=128
    x=rng.normal(size=(b,m.N))*m.sz;h=x*m.m.w[:m.N]
    t=time.time()
    for k,F,D in m.values(x,h,np.full(b,eref[i])):
        assert np.all(np.isfinite(F+D))
    print('basis per field, ms',1000*(time.time()-t)/b,flush=True)
if __name__=='__main__':check(150);check(300)
