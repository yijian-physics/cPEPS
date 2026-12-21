"""Strong ket and nonzero-mode identities for the absorbed binary-quartic cPEPS.
All row arrays use the old base marginal. No additional Gaussian reweighting.
"""
from pathlib import Path
import os,sys,io,json,hashlib,zipfile
import numpy as np
from scipy.special import roots_hermitenorm,logsumexp
here=Path(__file__).resolve().parent
root=Path(os.environ.get('SPHERE_ROOT',here.parents[1]/'assessment')).resolve()
past=root/'cpeps_criticality'/'descent_followup'
sys.path.insert(0,str(past/'engine'))
import quartic_rb as rb
idx=json.loads((past.parent/'source_stability_v1/CHECKPOINT_INDEX.json').read_text())['files']
def checked(p):
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==idx[p.relative_to(root).as_posix()]['sha256']
    return b
states=json.loads(checked(past/'contraction/MANIFEST.json'))['states']
raw_chunks=json.loads(checked(past/'fresh_hmc/STATE.json'))['chunks']
def load(L,begin=0,end=64,thin=1):
    j=[16,24].index(L)
    zips=[zipfile.ZipFile(f) for f in sorted((root/'cTNS').glob('sphere_cpeps_descent_followup_raw_0?.zip'))]
    payload={k:z for z in zips for k in z.namelist()}
    for a in raw_chunks[begin:end]:
        f='cpeps_criticality/descent_followup/fresh_hmc/'+a['file']
        b=payload[f].read(f)
        assert hashlib.sha256(b).hexdigest()==a['sha256']
        with np.load(io.BytesIO(b),allow_pickle=False) as z:
            raw=z['samples_'+str(j)][::thin].copy()
        with np.load(io.BytesIO(checked(past/'contraction'/a['file'])),allow_pickle=False) as z:
            orig=z[f'rows_L{L}_base_GH192'][::thin]
        yield raw.reshape(-1,2,2,(L+1)**2),orig.reshape(-1,11,5,5)
    for z in zips:z.close()

def dot4(f,g,weights):
    b=f.shape[0]
    poly=np.zeros((b,7))
    for i in range(4):
        poly[:,i:i+4]+=np.einsum('bn,bkn->bk',f[:,i]*weights,g)
    return poly

def trig(u,var,w):
    cm=rb.cosine_matrices(u,var,w)
    a,b=w[:,None],w[None,:]
    def sin(k,power):
        z=u[:,None,None]+1j*var*k
        return np.imag(z**power*np.exp(1j*u[:,None,None]*k-.5*var*k*k))
    j0=-.5*b*(sin(b+a,0)+sin(b-a,0))
    j1=-.5*b*(sin(b+a,1)+sin(b-a,1))
    return cm,j0,j1

class Kernel:
    def __init__(self,L):
        self.L=L
        self.state=states[f'L{L}_base']
        ev=rb.evaluator(self.state,order=32,angles=None)
        m,a=ev.m,ev.a
        self.ev,self.m,self.a=ev,m,a
        self.shift=a['chol'][0]@ev.axis/np.sqrt(2)
        self.b=self.shift/np.sqrt(m.area)
        self.k=ev.coefficients[:5]
        self.d=m.directions
        self.c=m.direction_covariances
        self.W=m.w
        self.r=a['physical_responses']
        self.Y=m.Y
        self.kvar=a['P']/(2*a['alpha']*a['B'])
        self.kvar[0]=0
        self.terms=['phi2','phi3','phi4','D2','p2_low','p3_low','p4_low','p2_mid','p3_mid','p4_mid']
        self.bands=[(m.ell>0).astype(float),((m.ell>0)&(m.ell<=3)).astype(float),((m.ell>3)&(m.ell<=8)).astype(float)]
        self.quad={}
    def quad_data(self,o):
        if o not in self.quad:
            u,w=roots_hermitenorm(o)
            w=w/np.sqrt(2*np.pi)
            ev=self.ev
            cm,j0,j1=trig(ev.sig*u,ev.var,np.array(ev.omega))
            nu=np.arange(9)*ev.omega[1]
            assert abs(np.asarray(ev.omega)-nu[:5]).max()<1e-13
            co=np.cos(ev.sig*u[:,None]*nu)*np.exp(-.5*ev.var*nu**2)
            si=np.sin(ev.sig*u[:,None]*nu[1:])*np.exp(-.5*ev.var*nu[1:]**2)
            self.quad[o]=np.vander(u,7,increasing=True).T,np.log(w),cm,j0,j1,co,si
        return self.quad[o]
    def prepare(self,z):
        ev,m,a=self.ev,self.m,self.a
        t=np.einsum('nij,bjn->bin',a['chol'],z[:,0])
        delta=np.einsum('nij,bjn->bin',a['minus_chol'],z[:,1])
        t[:,:,0]-=(z[:,0,:,0]@ev.axis)[:,None]*self.shift*np.sqrt(2)
        mu=np.sum(m.gamma*t,axis=1)/(np.sqrt(2)*a['B'])
        assert abs(mu[:,0]).max()<2e-12
        mu[:,0]=0.
        # Real-space layer fields at u=0. At fixed u add the spatially constant vector b*u.
        x=np.concatenate([(t+delta)/np.sqrt(2),(t-delta)/np.sqrt(2)])
        f=self.sf.to_grid(x) if hasattr(self,"sf") else x@self.Y
        phys=self.sf.to_grid(mu*m.F) if hasattr(self,"sf") else (mu*m.F)@self.Y
        q=phys**2
        p2=q@self.W
        p3=(phys*q)@self.W
        p4=q**2@self.W
        cv=a['cs']-ev.var/m.area
        n2=p2+m.area*cv
        n4=p4+6*cv*p2+3*m.area*cv**2
        E=a['eg']+.5*np.sum(a['D']*(mu*mu-a['P']/(2*a['alpha']*a['B'])),axis=1)-.5*a['D'][0]*ev.var+m.p.r/2*n2+m.p.g/24*n4
        n41=4*p3/np.sqrt(m.area)
        n42=6*(p2/m.area+cv)
        etc=np.column_stack([E,n2,n4,n41,n42])
        shells=[]
        for l in range(1,5):
            ix=m.ell==l
            shells.append(np.sum(mu[:,ix]**2,axis=1)+np.sum(.5/a['B'][ix]))
        phys2=self.sf.from_grid(q*self.W) if hasattr(self,"sf") else (q*self.W)@self.Y.T
        phys3=self.sf.from_grid(q*phys*self.W) if hasattr(self,"sf") else (q*phys*self.W)@self.Y.T
        return x,f,mu,etc,shells,phys2,phys3
    def polys(self,base,k=None):
        m,a,d=self.m,self.a,self.d
        x,f,mu,etc,shells,p2,p3=base
        if k is None:k=self.k
        b=self.b
        udir=d@b
        scale=k/(6*m.beta**4)
        trace=(d@self.r)**2@m.A/m.area
        # Cubic physical derivatives of U, quadratic trace and quartic action.
        h=np.zeros((len(x),4,m.n))
        g0=np.zeros_like(f)
        g1=np.zeros_like(f)
        S=np.zeros((len(x),5))
        K=np.zeros((len(x),3))
        for j,v in enumerate(d):
            y=f[:,0]*v[0]+f[:,1]*v[1]
            c=self.c[j]
            y2=y*y
            s=scale[j]
            ab=udir[j]
            q0=s*(y*(y2-3*c))
            q1=3*s*ab*(y2-c)
            g0+=q0[:,None,:]*v[None,:,None]
            g1+=q1[:,None,:]*v[None,:,None]
            S[:,0]+=(s/4)*(y2*(y2-6*c)@self.W)
            S[:,1]+=ab*(q0@self.W)
            S[:,2]+=.5*ab*(q1@self.W)
            avg=(x[:,0,0]*v[0]+x[:,1,0]*v[1])*np.sqrt(m.area)
            S[:,3]+=s*ab**3*avg
            S[:,4]+=.25*s*ab**4*m.area
            response=v@self.r
            h[:,2,:]+=(3*s*ab**2)*(x[:,0]*v[0]+x[:,1]*v[1])*response
            h[:,3,0]+=s*ab**3*np.sqrt(m.area)*response[0]
            K[:,0]+=3*s*trace[j]*(y2@self.W-c*m.area)
            K[:,1]+=6*s*trace[j]*ab*avg
            K[:,2]+=3*s*trace[j]*ab**2*m.area
        for j,g in enumerate((g0,g1)):
            h[:,j]=np.sum((self.sf.from_grid(g*self.W) if hasattr(self,"sf") else (g*self.W)@self.Y.T)*self.r[None,:,:],axis=1)
        h,hp=np.split(h,2)
        k1,k2=np.split(K,2)
        S=sum(np.split(S,2))
        hw=.5*dot4(h,hp,m.A)
        def strong(h,K):
            q=-.5*dot4(h,h,m.A)
            q[:,:3]+=.5*K
            q[:,:4]-=np.einsum('bn,bkn->bk',mu*(a['alpha']*m.A),h)
            return q
        left=strong(h,k1)
        right=strong(hp,k2)
        # Exact integration by parts for nonzero harmonics of the conditional physical mean.
        force=(h+hp)/(2*a['alpha'])
        force[:,0]+=mu
        force[:,:,0]=0.
        controls=[]
        for j,band in enumerate(self.bands):
            lin=np.einsum('bn,bkn->bk',mu*m.F**2*band,force)
            lin[:,0]-=np.sum(self.kvar*m.F**2*band)
            cub=np.einsum('bn,bkn->bk',p2*m.F*band,force)
            quart=np.einsum('bn,bkn->bk',p3*m.F*band,force)
            quart[:,0]-=3*np.sum(self.kvar*m.F**2*band)/m.area*(etc[:,1]-m.area*(a['cs']-self.ev.var/m.area))
            controls.extend([lin,cub,quart])
            if j==0:
                dl=np.einsum('bn,bkn->bk',mu*a['D'],force)
                dl[:,0]-=np.sum(self.kvar*a['D'])
                controls.append(dl)
        return S,hw,left,right,h[:,:,0],hp[:,:,0],np.stack(controls,1)
    def integrate(self,base,polys,o=192,ref=None):
        ev,m,a=self.ev,self.m,self.a
        S,hw,ql,qr,h,hp,controls=polys
        x,f,mu,etc,shells,p2,p3=base
        P,lw,cm,j0,j1,co,si=self.quad_data(o)
        N,X,X2,X3,X4=cm['powers']
        W=lw-S@P[:5]
        z=logsumexp(W if ref is None else lw-ref@P[:5],axis=1)
        W=np.exp(W-z[:,None])
        def mat(w,F): return (w@F.reshape(o,-1)).reshape(-1,5,5)
        E,n2,n4,n41,n42=etc.T[:,:,None,None]
        nr=mat(W,N)
        x1,x2,x4=[mat(W,t) for t in (X,X2,X4)]
        vpot=E*nr+.5*(a['D'][0]+m.p.r)*x2+m.p.g/24*(n41*x1+n42*x2+x4/m.area)
        wh=W*(h@P[:4])
        whp=W*(hp@P[:4])
        weak=vpot+mat(W*(hw@P),N)+mat(W,cm['kinetic'])+mat(wh+whp,cm['cross'])
        rows=np.stack([nr,weak,x2,x4,n2*nr+x2,x2,*[v[:,None,None]*nr for v in shells],n4*nr+n41*x1+n42*x2+x4/m.area],1)
        pterm=vpot+mat(W,a['alpha'][0]*j1+.5*np.array(ev.omega)[None,None,:]**2*N)
        hterm=j0-a['alpha'][0]*X
        strong=pterm+mat(W*(qr@P),N)+mat(whp,hterm)
        strongL=pterm+mat(W*(ql@P),N)+mat(wh,hterm)
        pair=.5*(strong+strongL)
        # Each scalar control lives in the nonzero directions. Source cosines/sines are independent of those coordinates.
        cv=(controls@P[:4])*W[:,None,:]
        features=[]
        for i,name in enumerate(self.terms):
            features.append(cv[:,i]@(si if '3' in name else co))
        return dict(rows=rows,strong=strong,pair=pair,cv=np.concatenate(features,axis=1),bound=np.max(W[:,:4].sum(1)+W[:,-4:].sum(1)))
    def compute(self,z,order=192,batch=32,k=None):
        parts=[]
        for start in range(0,len(z),batch):
            base=self.prepare(z[start:start+batch])
            poly=self.polys(base)
            parts.append(self.integrate(base,poly,order) if k is None else self.integrate(base,self.polys(base,k),order,poly[0]))
        return {key:np.concatenate([p[key] for p in parts]) if key!='bound' else max(p[key] for p in parts) for key in parts[0]}
