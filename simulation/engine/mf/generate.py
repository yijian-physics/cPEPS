"""One independent pilot per replica and geometry/size. No samples shared."""
import os,sys,hashlib,time,multiprocessing as mp
from pathlib import Path
import numpy as np
import hmass as hm,simulate,project_mass as pr,balance
from design import *
def setup(t):
    global tag,m,n,flow,labels,ix,deg,a,root
    tag=t
    root=Path('draws')/tag
    root.mkdir(parents=True,exist_ok=True)
    s=pr.s
    s.params(tag)
    s.B=dict(np.load(s.of/'maps.npz'))
    if tag[0]=='s':s.sp.groups=s.sp.groups[:1]
    hm.init(tag)
    m=hm.m
    flow=m.flow if tag[0]=='s' else hm.a.flat.mt.b.flow
    n=flow.n
    if tag=='t200':
        np.testing.assert_array_equal(hm.a.flat.mt.b.which[:n],np.arange(n))
        np.testing.assert_allclose(m.a[:n],flow.m.a[:n])
    sh=(m.l if tag[0]=='s' else m.n2)[:n]
    labels,ix,deg=np.unique(sh,return_inverse=True,return_counts=True)
    a=np.sqrt(2*m.a[:n])
    print('active',tag,n,len(deg),'mass',base(tag),'shift',hm.dm,flush=True)
def pilot(rng,j):
    err=0.
    if tag[0]=='s':
        x,ll,p=flow.draw(rng,B,22,5.,return_p=True)
        if j%4:
            wide=balance.wide
            ll+=np.log(wide).sum()-(x[:,:9]**2)@((wide*wide-1)*m.a[:9])
            x[:,:9]*=wide
        mix2=balance.inverse_log_ratio(m,x,p,not j%4)
        l0,l1=(mix2,ll) if j%4 else (ll,mix2)
        mix=-np.logaddexp(np.log(.25)-l0,np.log(.75)-l1)
        if j<2:err=np.abs(balance.inverse_log_ratio(m,x,p,bool(j%4))-ll).max()
    else:
        x,mix=flow.draw(rng,B,22,5.,.13)
        if tag=='t200':
            y=x
            x=rng.standard_normal((B,m.n))/np.sqrt(2*m.a)
            x[:,hm.a.flat.mt.b.which]=y
    return x,mix,err
def kick(z,k,g):
    t=k/22
    f=(1-t)*(g**-2-1)*z
    if k:f+=2*t*flow.grad(z/a)/a
    v=f*((5./22) if 0<k<22 else .5*(5./22))
    return v/np.maximum(1.,np.linalg.norm(v,axis=1)/np.sqrt(n))[:,None]
def measure(rng,g,verify):
    x=rng.standard_normal((B,m.n))/np.sqrt(2*m.a)
    z=x[:,:n]*a;p=rng.standard_normal(z.shape)
    ll=2*np.log(g).sum()+.5*(z*z+p*p).sum(1)
    if verify:z0=z.copy();p0=p.copy()
    z*=g
    c,s=np.cos(5./22),np.sin(5./22)
    for k in range(23):
        p-=kick(z,k,g)
        if k<22:z,p=c*z+s*p,c*p-s*z
    z*=g
    x[:,:n]=z/a
    ll-=.5*(z*z+p*p).sum(1)
    err=0.
    if verify:
        z=x[:,:n]*a
        rr=2*np.log(g).sum()-.5*(z*z+p*p).sum(1)
        z/=g
        for k in range(22,-1,-1):
            if k<22:z,p=c*z-s*p,c*p+s*z
            p+=kick(z,k,g)
        z/=g
        rr+=.5*(z*z+p*p).sum(1)
        err=max(abs(z-z0).max(),abs(p-p0).max(),abs(rr-ll).max())
    return x,ll,err
def save(path,**data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,**data)
    tmp.replace(path)
def task(pair):
    r,j=pair
    path=root/('%d_%d_%04d.npz'%(stage,r,j))
    if path.exists():return
    seed=key(tag,r,stage,j)
    rng=np.random.default_rng(seed)
    t=time.process_time()
    x,ll,err=pilot(rng,j) if stage==0 else measure(rng,scales[r],j%64==0)
    assert err<1.e-8,err
    h=hashlib.sha256(x.tobytes()).hexdigest()
    t1=time.process_time()
    u,e,z=hm.evalx(x)
    w=np.exp(ll-2*u)
    assert np.isfinite(w).all() and w.sum()>0
    t2=time.process_time()
    if stage==0:
        data=dict(shell=np.bincount(ix,weights=w@(2*m.a[:n]*x[:,:n]**2))/deg)
    else:
        xx,hx,e,V,_=simulate.record(x,e,z,w)
        data=pr.project(xx,hx,e,V,w)
        assert set(data)==set(fields(tag))
        data.update(x0=x[:,0].copy(),e=e,V=V)
    assert all(np.isfinite(v).all() for v in data.values())
    save(path,seed=seed,digest=h,w=w,err=err,timing=[t1-t,t2-t1,time.process_time()-t2],**data)
def run(t,nproc):
    global stage,scales
    assert t in TAGS
    start=time.monotonic()
    setup(t)
    for stage in (0,1):
        count=PILOT if stage==0 else batches(t)
        jobs=[(r,j) for j in range(count) for r in (0,1)]
        with mp.get_context('fork').Pool(nproc) as pool:
            for i,_ in enumerate(pool.imap_unordered(task,jobs),1):
                if i%64==0 or i in (1,nproc):print(t,stage,i,'/',len(jobs),'elapsed',round(time.monotonic()-start,2),flush=True)
        if stage==0:
            scales=[]
            for r in (0,1):
                acc=np.zeros(len(deg));sw=sw2=0.
                for j in range(count):
                    with np.load(root/('0_%d_%04d.npz'%(r,j))) as f:
                        w=f['w'];acc+=f['shell'];sw+=w.sum();sw2+=w@w
                var=acc/sw
                d=np.maximum(1.,var)**.25
                print('pilot',tag,r,sw**2/sw2,d[:6],flush=True)
                scales.append(d[ix])
                save(root/('pilot_%d.npz'%r),labels=labels,deg=deg,d=d,var=var,sw=sw,sw2=sw2)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
