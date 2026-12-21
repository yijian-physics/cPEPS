from analysis import *
from contract import fitted,extract
from scipy.stats import rankdata
from scipy.special import ndtri
def rh(x):
    n=len(x)//2
    y=np.concatenate([x[:n],x[-n:]],axis=1)
    def r(v):
        z=ndtri((rankdata(v).reshape(v.shape)-.375)/(v.size+.25))
        W=z.var(0,ddof=1).mean()
        return np.sqrt((n-1)/n+z.mean(0).var(ddof=1)/W)
    return max(r(y),r(abs(y-np.median(y))))
def monitor(v):
    x=v.reshape(-1,4)
    return [rh(x[:1024]),rh(x[1024:])]
def energy(v,c):
    pair=c@v[...,:2,:,:]@c
    return pair[...,1]/pair[...,0]
def einfluence(v,c):
    z=c@v[:,:2]@c
    return (z[:,1]-energy(v.mean(0),c)*z[:,0])/z[:,0].mean()
def support(x,c):
    w=(c@x[:,0]@c).reshape(-1,4)
    def ess(z,axis=None):return np.mean(z,axis=axis)**2/np.mean(z*z,axis=axis)
    return dict(minimum=w.min(),fraction=ess(w),by_chain=[ess(w[:1024],0),ess(w[1024:],0)],max_share=w.max()/w.sum())
def jack(m,reps):
    n=len(reps)
    err=np.std(reps,axis=0,ddof=1)*(n-1)/np.sqrt(n);q=student.ppf(.975,n-1)
    return dict(value=m,se=err,lo=m-q*err,hi=m+q*err)
def step(a,b,c,d,t):
    g0=reduce_rows(a,t);g1=reduce_rows(b,t);n=len(g0)
    M=g0.mean(0);N=g1.mean(0)
    delta=energy(N,d)-energy(M,c)
    j=energy((n*N-g1)/(n-1),d)-energy((n*M-g0)/(n-1),c)
    return jack(delta,j)
def refit(r,b,tilt):
    g=reduce_rows(r,b);n=len(g)
    M=g.mean(0)
    def extract(M):
        E,C,y,h,t=geom(M)
        u,x=val(y)
        return np.array([u,x,u-tilt*x,E[0],E[1]-E[0],np.linalg.cond(M[0])])
    return jack(extract(M),np.array([extract((n*M-h)/(n-1)) for h in g]))
def collect(L):
    def read(i):
        with np.load(scratch/f'fresh_{L}_{i:02d}.npz') as f:return dict(f)
    v=[read(i) for i in range(64)]
    keys=sorted(k for k in v[0] if 'audit' not in k and k!='cpu')
    return {k:np.concatenate([p[k] for p in v]) for k in keys},np.sum([p['cpu'] for p in v],0),max(p[k] for p in v for k in p if 'audit' in k)
def bootstrap(S,b):
    v={k:reduce_rows(s,b) for k,s in S.items()}
    n=len(v['weak'])
    ix=np.random.default_rng(12122026).integers(0,n,(4096,n))
    base=np.var(v['weak'][ix],axis=1)
    result={}
    for k,x in v.items():
        delta=x-x.mean(0)
        ratio=np.var(x[ ix ],axis=1)/base
        lo,hi=np.quantile(ratio,[.025,.975],axis=0)
        result[k]=dict(se=x.std(axis=0,ddof=1)/np.sqrt(n),var_ratio=x.var(0)/v['weak'].var(0),lower=lo,upper=hi)
    return result
def controlled(data,B):
    return apply(data['rows'],controls(data,'mix'),B)
def run(L):
    d,cpu,err=collect(L)
    F=fitted(L);B=F['B'];c=F['base_source'];h=F['candidate_source']
    # Weak and controlled matrices for both proposals and quadrature orders.
    a=extract(d,'a');y=extract(d,'b')
    base=a['rows'];cand=y['rows']
    ca=controlled(a,B);cy=controlled(y,B)
    ca2=controlled(extract(d,'a','2'),B);cy2=controlled(extract(d,'b','2'),B)
    G=geom(F['train_controlled'])
    S={'weak':scores(G,base),'mix':scores(G,ca),
       'cv':scores(G,apply(base,controls(a,'cv'),F['cv_only']))}
    for k in ['strong','pair']:
        v=base.copy();v[:,1]=a[k];S[k]=scores(G,v)
    # Paired, length-64 blocks sufficient for full refits and end point checks.
    g=dict(base=ca,candidate=cy,base256=ca2,candidate256=cy2,raw=base,raw_candidate=cand)
    gg={k:reduce_rows(v,64) for k,v in g.items()}
    np.savez_compressed(here/f'blocks{L}.npz',**gg,**{'score_'+k:reduce_rows(v,64) for k,v in S.items()})
    sd=einfluence(cy,h)-einfluence(ca,c)
    diag=dict(weak_T=monitor(S['weak'][:,4]),mix_T=monitor(S['mix'][:,4]),delta_energy=monitor(sd),
        baseline_weight=support(base,c),candidate_weight=support(cand,h),
        min_overlap={k:np.linalg.eigvalsh(x.mean(0)[0]).min() for k,x in gg.items()},
        max_quad_scaled={k:np.max(abs(v-d[k+'2'])/(1+abs(v))) for k,v in d.items() if not k.endswith('2')},
        max_pair_asymmetry=max(abs(z['pair']-z['pair'].transpose(0,2,1)).max() for z in (a,y)),
        reconstruction_scaled_error=err,cpu_seconds=cpu)
    out=dict(diagnostics=diag,columns=['s1','s2','U','X','T','energy'],refit_columns=['U','X','U-tilt*X','energy','gap','condition'],
        slope=G[-1],blocks={})
    for t in [64,128,256]:
        stat=bootstrap(S,t)
        st=step(ca,cy,c,h,t);raw=step(base,cand,c,h,t)
        alt=step(base,cand,F['raw_base_source'],F['raw_candidate_source'],t)
        checks=step(ca2,cy2,c,h,t)
        out['blocks'][t]=dict(influence=stat,step=st,raw_same_sources=raw,raw_initial_sources=alt,quad_step=checks,
           refit={k:refit(v,t,G[-1]) for k,v in g.items()})
    p=out['blocks'][128]
    diag['pass']=bool(max(diag[k][i] for k in ['weak_T','mix_T','delta_energy'] for i in range(2))<1.01 and min(diag['min_overlap'].values())>0 and
        all(diag[k]['fraction']>.5 and np.min(diag[k]['by_chain'])>.2 and diag[k]['minimum']>=-1.e-12 for k in ['baseline_weight','candidate_weight']) and
        abs(p['step']['value']-p['quad_step']['value'])<1.e-3*p['step']['se'])
    out['tensor_pass']=bool(diag['pass'] and p['step']['hi']<0 and p['quad_step']['hi']<0)
    out['variance_pass']=bool(diag['pass'] and p['influence']['mix']['upper'][4]<1)
    return out
if __name__=='__main__':
    results={}
    for L in [16,24]:
        r=run(L);results[L]=r;p=r['blocks'][128]
        print(L,r['tensor_pass'],r['variance_pass'],r['diagnostics'])
        for t,st in r['blocks'].items():
            print(t,'ratio',st['influence']['mix']['var_ratio'].round(4),'T',st['influence']['mix']['lower'][4],st['influence']['mix']['upper'][4],'step',st['step'])
        for k,a in p['influence'].items():print(k,a['se'].round(6))
        for k in ['raw','base','candidate']:print(k,p['refit'][k]['value'],p['refit'][k]['se'])
        print('raw step',p['raw_same_sources'])
    write(here/'evaluation.json',results)
