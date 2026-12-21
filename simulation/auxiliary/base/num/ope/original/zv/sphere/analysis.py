import numpy as np, json, sys, os, hashlib
from pathlib import Path
from scipy.linalg import eigh
from scipy.stats import t as student
here=Path(__file__).resolve().parent
scratch=Path(os.environ.get('SPHERE_CACHE',here.parents[1]/'temp')).resolve()
ell=np.arange(3); fac=(2*ell+1)*np.sqrt(1+ell*(ell+1)/256)
def val(y):
    s=y[...,5:8]/fac
    return np.stack([1-y[...,3]/(3*y[...,2]**2),(s[...,1]-s[...,2])/(s[...,0]-s[...,1])],-1)
def dval(y,d):
    du=2*y[3]*d[...,2]/(3*y[2]**3)-d[...,3]/(3*y[2]**2)
    s=y[5:8]/fac
    ds=d[...,5:8]/fac
    dx=((ds[...,1]-ds[...,2])-(s[1]-s[2])/(s[0]-s[1])*(ds[...,0]-ds[...,1]))/(s[0]-s[1])
    return np.stack([du,dx],axis=-1)
def geom(M):
    E,C=eigh(M[1],M[0])
    c=C[:,0]
    y=c@M@c
    h=dval(y,2*((M@c)@C[:,1:]).T)
    dm=((C[:,1:].T@(M[4]/2)@c)/(E[0]-E[1:]))@h
    return E,C,y,h,dm[0]/dm[1]
def scores(G,r):
    E,C,y,h,tilt=G
    c=C[:,0]
    v=c@r@c
    s=((r[:,1]-E[0]*r[:,0])@c)@C[:,1:]/(E[0]-E[1:])
    both=dval(y,v-v[:,:1]*y)+s@h
    return np.column_stack([s[:,:2],both,both[:,0]-tilt*both[:,1],v[:,1]-E[0]*v[:,0]])
def load_cache(L,label='dev'):
    chunks=[scratch/f'{label}_{L}_{i:02d}.npz' for i in range(64)]
    def read(p):
        with np.load(p) as data:return {k:data[k] for k in data}
    v=[read(p) for p in chunks]
    return {k:(np.concatenate([a[k] for a in v]) if k in ['rows','cv','pair','strong','cr','ccv','cpair'] else np.array([a[k] for a in v])) for k in v[0]}
def controls(D,mode):
    diff=D['pair']-D['rows'][:,1]
    if mode=='cv':return D['cv']
    if mode=='paircv':return diff[:,0]
    if mode=='mix':return np.c_[D['cv'],diff[:,0],diff[:,:,4]]
    if mode=='both':return np.c_[D['cv'],(D['pair']-D['rows'][:,1]).reshape(len(diff),25)]
    raise ValueError(mode)
def train(r,F,ridge=.001):
    z=F-F.mean(0)
    scale=z.std(0)
    z/=scale
    A=z.T@z/len(z)+ridge*np.eye(z.shape[1])
    B=z.T@r.reshape(len(r),-1)/len(z)
    return np.linalg.solve(A,B)/scale[:,None]
def apply(r,F,beta):return r-(F@beta).reshape(r.shape)
def reduce_rows(r,b):
    return r.reshape(-1,4*b,*r.shape[1:]).mean(1)
def write(p,output):
    temp=Path(str(p)+'.tmp')
    temp.write_text(json.dumps(output,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
    temp.replace(p)
def develop(D):
    r=D['rows'];n=len(r)
    results={}
    for first in [0,2]:
        train_index=(np.arange(n)%4//2==first//2)
        test=~train_index
        fit=r[train_index].mean(0)
        G=geom(fit)
        def vp(rr):
            s=scores(G,rr)
            return np.stack([s.var(0)]+[s.reshape(-1,2*b,6).mean(1).var(0) for b in [64,128,256]])
        methods={'weak':vp(r[test])}
        for key in ['strong','pair']:
            alt=r[test].copy();alt[:,1]=D[key][test]
            methods[key]=vp(alt)
        for mode in ['cv','mix','both']:
            F=controls(D,mode)
            for ridge in [.001,.03,.3]:
                B=train(r[train_index],F[train_index],ridge)
                cr=apply(r[test],F[test],B)
                methods[mode+str(ridge)]=vp(cr)
        results[first]=methods
    combined={k:(results[0][k]+results[2][k])/(results[0]['weak']+results[2]['weak']) for k in results[0]}
    return dict(ratios=combined,variances_by_training_half=results,columns=["s1","s2","U","X","T","E"],averaging=["row",64,128,256])
if __name__=='__main__':
    out={}
    for L in [16,24]:
        D=load_cache(L)
        res=develop(D)
        for k,x in res['ratios'].items():
            print(L,k,np.round(x[2],4),'T by block',np.round(x[:,4],4))
        out[L]=res
    write(here/'development.json',out)
