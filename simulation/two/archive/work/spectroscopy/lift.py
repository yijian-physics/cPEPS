from operators import *
from scipy.special import sph_harm_y,roots_legendre
from functools import lru_cache
# K, D, extra terms included. 3 and 4 add coupled radial insertions.
expanded=[(15,6,2),(19,8,2),(21,8,2),(21,8,3),(21,8,4),(23,8,4),(23,10,4)]
def harmonics(j,R):
    u,w=roots_legendre(8)
    b=2*np.pi*np.arange(16)/16;th=np.arccos(u)
    z=sph_harm_y(j,np.arange(j+1)[:,None,None],th[None,:,None],b[None,None,:])/R
    y=[z[0].real]
    for a in z[1:]:y.extend([np.sqrt(2)*a.real,np.sqrt(2)*a.imag])
    return np.array(y).reshape(2*j+1,-1),np.repeat(w,16)*R*R*(2*np.pi/16)
@lru_cache(None)
def gaunt(j,l,k,R):
    u,w=harmonics(j,R);a,_=harmonics(l,R);b,_=harmonics(k,R)
    G=np.einsum('ij,kj,lj->ikl',u*w,a,b)
    norms=np.sqrt((G**2).sum((1,2)));assert np.min(norms)>1e-8 and np.ptp(norms)<1.e-11
    return G/norms[0],norms[0]
class Lift(Basis):
 def __init__(self,i,zoom=.11):
    super().__init__(i)
    self.zoom=zoom
    self.ad=[]
    for j in range(4):
        for l in range(4):
            for k in range(1,4):
                if (l+k+j)%2 or not abs(l-k)<=j<=k+l or (max(l,k)==3 and l+k>5):continue
                G,norm=gaunt(j,l,k,self.m.R)
                for y in [0,1,2,3,4,5]:
                    for r in [2,3,4]:
                        if r==4 and y not in (1,2):continue
                        if max(l,k)>2 and (r==4 or y not in (0,1,2)):continue
                        if r==2 and y in (4,5):continue
                        grade=3 if y in (0,1,2) and r<=3 and max(l,k)<=2 else 4
                        a=self.terms[y][1][2]
                        self.ch[j].append((r+1,0,grade,(len(self.ad),)))
                        self.ad.append((j,l,k,y,r,G,norm,a))
    for key in keys:
        j,s=map(int,key);z=self.info[key]
        arr=[]
        for b,info in enumerate(self.ch[j]):
            r,t,grade,idx=info
            if grade<=2:continue
            p0=(r+s)%2
            for p in range(p0,4,2):
                if p>=2 and (grade>3 or r>4):continue
                arr.append((b,p,t+p0,r+p,grade))
        self.info[key]=np.vstack((z,arr))
    self.ids={key:[np.flatnonzero((v[:,2]<=K)&(v[:,3]<=D)&(v[:,4]<=r)) for K,D,r in expanded] for key,v in self.info.items()}
 def variable(self,x,h):
    z=x[:,0]/self.sz[0];a=h[:,0]/self.sz[0];c=self.zoom
    d=1/np.sqrt(1+c*z*z);s=self.lap[0]
    return z*d,a*d**3+1.5*c*s*z*d**5,s*d**6
 def extra(self,x,h,loc):
    ans=[]
    for j,l,k,y,r,G,norm,f in self.ad:
        sl=slice(l*l,(l+1)**2);sk=slice(k*k,(k+1)**2);sj=slice(j*j,(j+1)**2)
        Q=loc[y][:,r-2,0,sl];Z=loc[y][:,r-2,1,sl];Y=x[:,sk];H=h[:,sk]
        # D(fg) includes -A grad f dot grad g. The coupled cross derivative
        # reduces to one lower power by the spherical harmonic addition theorem.
        sub=loc[y][:,r-3,0,sj] if r>=3 else x[:,sj]*f[sj]
        A=G.reshape(2*j+1,-1).T
        v=(Q[:,:,None]*Y[:,None,:]).reshape(len(x),-1)@A
        g=(Z[:,:,None]*Y[:,None,:]+Q[:,:,None]*H[:,None,:]).reshape(len(x),-1)@A
        g-=sub*(self.m.A[k*k]*norm*r*f[k*k])
        ans.append((v,g))
    return ans
if __name__=='__main__':
 import operators
 operators.Basis=Lift
 operators.check(300)
