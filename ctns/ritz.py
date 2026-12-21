"""The original spacing root and joint torus diagonalization routines."""
import numpy as np
from scipy.linalg import eigvalsh

def trans(a):return a.swapaxes(-1,-2)
def mass_root(data, r):
    m=.235 if r==3 else .2188+.147/r**2
    d={}
    with np.load(data/('s%d.npz'%round(100*r))) as a:
        for k in ['00','01','11','20']:
            n=3 if k=='00' else 2
            assert a[k].shape==(2,512 if r==4 else 256,3,n,n)
            x=a[k].reshape(-1,4,3,n,n).sum(1)
            t=x.sum(0,keepdims=True)
            S,H,V=np.moveaxis(np.concatenate([t,t-x]),1,0)
            B=np.linalg.inv(np.linalg.cholesky(S))
            d[k]=[B@(.5*(q+trans(q)))@trans(B) for q in (H,V)]
    def spacing(dm):
        E={}
        for k,(h,v) in d.items():
            e,u=np.linalg.eigh(h+np.asarray(dm)[...,None,None]*v)
            E[k]=np.stack((e[:,0],(trans(u)@v@u)[:,0,0]),axis=1)
        g=E['20']-E['00']
        y=E['11']-E['01']
        s=3*y[:,0]/g[:,0]
        ds=(3*y[:,1]-s*g[:,1])/g[:,0]
        return s,ds
    s,ds=spacing(0.)
    dm=(1-s)/ds
    for _ in range(7):
        s,ds=spacing(dm)
        dm-=(s-1)/ds
    assert max(abs(spacing(dm)[0]-1))<1.e-10
    estimates=m+dm
    return estimates[0],np.std(estimates[1:])*np.sqrt(len(estimates)-2),512*(len(estimates)-1)

def tr(A):return A.swapaxes(-1,-2)
def energies(blocks,dm=0.):
    result={}
    for k,arr in blocks.items():
        if k=='sample':continue
        tot=arr.sum(0,keepdims=True)
        s,h,v=np.moveaxis(np.concatenate([tot,tot-arr]),1,0)
        B=np.linalg.inv(np.linalg.cholesky(s))
        h=h+dm*v
        A=B@h@tr(B)
        result[k]=np.linalg.eigvalsh(.5*(A+tr(A)))
        independent=eigvalsh(.5*(h[0]+h[0].T),.5*(s[0]+s[0].T))
        np.testing.assert_allclose(result[k][0],independent,atol=1.e-10,rtol=1.e-10)
    gaps={k:e-result['00'][:,0,None] for k,e in result.items()}
    unit=gaps['01'][:,0,None]
    assert (unit>0).all()
    return {k:e/unit for k,e in gaps.items()},gaps
