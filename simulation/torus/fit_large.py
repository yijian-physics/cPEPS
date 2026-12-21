"""Memory-bounded version of levels21.fit for a full, unsplit real sector.
LAPACK DGEEV returns the real and imaginary parts of each complex pair in
adjacent real columns. Retain only the same eight columns as levels21.fit.
"""
from pathlib import Path
import sys,resource,time,os
import numpy as np
import scipy.linalg as la
from threadpoolctl import threadpool_limits
def fit(S,H,count=8,progress=lambda *x:None):
    n=len(S)
    assert S.shape==H.shape==(n,n)
    d=1/np.sqrt(S.diagonal())
    a=np.empty((n,n),order='F')
    np.multiply(S,d,out=a);a*=d[:,None]
    progress('scaled')
    s,q=la.eigh(a,overwrite_a=True);del a
    l=s.min()/s.max()
    assert l>1.e-10,l
    progress('overlap spectrum',l)
    q*=d[:,None];q/=np.sqrt(s)
    A=q.T@H
    J=np.empty((n,n),order='F')
    np.matmul(A,q,out=J);del A
    progress('whitened')
    work,info=la.lapack.dgeev_lwork(n,compute_vl=0,compute_vr=1)
    assert info==0
    wr,wi,_,R,info=la.lapack.dgeev(J,compute_vl=0,compute_vr=1,lwork=int(work),overwrite_a=1)
    assert info==0
    del J
    progress('full right eigensystem')
    idx=[]
    for j in np.argsort(wr):
        if wi[j]<0:continue
        idx.append(j)
        if wi[j]>0:idx.append(j+1)
        if len(idx)>=count:break
    idx=idx[:count]
    T=q@np.ascontiguousarray(R[:,idx]);E=wr[idx]+1j*wi[idx]
    del R,q
    return T,E,l
if __name__=='__main__':
    root=Path(__file__).resolve().parent/'T20'
    start=time.time()
    def progress(*x):print(round(time.time()-start,1),*x,'peak kB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    src=root/'logs/gram210.npy'
    S,H=np.load(src,mmap_mode='r')
    n=len(S)
    assert n==8341
    with threadpool_limits(limits=int(os.environ.get('FIT_BLAS','4')),user_api='blas'):
        T,E,l=fit(S,H,progress=progress)
        progress('saved vectors',E)
        assert np.isfinite(T).all() and (E.imag==0).all()
        res=H@T-(S@T)*E.real
        err=np.linalg.norm(res,axis=0)/np.linalg.norm(H@T,axis=0)
        progress('relative residual',err)
        assert max(err)<1.e-6
        dest=root/'maps/S210.npz'
        with dest.with_suffix('.part').open('wb') as f:
            np.savez(f,T=T,E=E,min_rel=[l],block_dims=[[n,1]],time_s=time.time()-start)
        dest.with_suffix('.part').replace(dest)
