from estimator import *
import time
from produce import scratch
os.environ['CPEPS_ROOT']=str(root)
sys.path.append(str(here.parent/'fresh'))
from sampler import SeparableField
from analysis import controls,apply
def fitted(L):
    return {key:np.asarray(v) if isinstance(v,list) else v for key,v in json.loads((here/f'fit{L}.json').read_text()).items()}
class Speed(Kernel):
    def __init__(self,L):
        super().__init__(L)
        self.sf=SeparableField(self.m)
def pair(K,raw,theta,batch=32):
    ev=K.ev
    t=ev.t.copy();t[2:8]=theta[2:8]
    k=ev.m.action_coefficients(t)[:5]
    rows=[];timing=np.zeros(4)
    for i in range(0,len(raw),batch):
        clk=time.process_time()
        b=K.prepare(raw[i:i+batch])
        p=K.polys(b)
        a=K.integrate(b,p)
        timing[0]+=time.process_time()-clk
        clk=time.process_time()
        q=K.polys(b,k)
        c=K.integrate(b,q,ref=p[0])
        timing[1]+=time.process_time()-clk
        clk=time.process_time()
        a2=K.integrate(b,p,256);c2=K.integrate(b,q,256,ref=p[0])
        timing[2]+=time.process_time()-clk
        out={}
        for line,first,second in [('a',a,a2),('b',c,c2)]:
            for key in ['rows','pair','cv','strong']:
                out[line+key]=first[key]
                out[line+key+'2']=second[key]
        rows.append(out)
    out={k:np.concatenate([d[k] for d in rows]) for k in rows[0]}
    out['cpu']=timing
    return out
def prep(L):
    paths=here.parent/'fresh'
    both=[]
    for suffix in ['','_extra']:
        rec=json.loads((paths/f'receipt{suffix}.json').read_text())
        key=f'samples_{[16,24].index(L)}'
        with np.load(paths/f'samples{suffix}.npz',allow_pickle=False) as z:
            q=z[key]
            assert hashlib.sha256(q.tobytes()).hexdigest()==rec['array_sha256'][key]
            both.append(q)
    r=np.concatenate(both)
    assert r.shape==(4096,4,2,2,(L+1)**2)
    np.save(scratch/f'freshraw{L}.npy',r.reshape(-1,2,2,(L+1)**2))
def deploy(L,beg,end):
    raw=np.load(scratch/f'freshraw{L}.npy',mmap_mode='r')
    K=Speed(L)
    theta=fitted(L)['new_theta']
    for i in range(beg,end):
        path=scratch/f'fresh_{L}_{i:02d}.npz'
        if path.exists():continue
        r=raw[i*256:(i+1)*256]
        v=pair(K,r,theta)
        if i in [0,32,63]:
            from quartic_rb import build_features,QuarticRBCache
            arr,meta=build_features(K.state,r[:8])
            obj=QuarticRBCache(arr,meta)
            for a,t in [('a',K.state['theta']),('b',theta)]:
                old=obj.evaluate(t,gradient=False,observers=True)['row_matrices']
                v[a+'audit']=np.max(abs(old-v[a+'rows'][:8])/(1+abs(old)))
                assert v[a+'audit']<1e-8
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,**v)
        tmp.replace(path)
        if i==beg:print('first chunk',L,beg,v['cpu'],flush=True)
def extract(D,prefix,order=''):
    return {k:D[prefix+k+order] for k in ['rows','cv','pair','strong']}
def trial(L):
    from train import paired_en
    K=Speed(L);F=fitted(L);theta=F['new_theta']
    allp=[];errs=[]
    for i,(raw,old) in enumerate(load(L,0,8)):
        v=pair(K,raw,theta)
        allp.append(v)
        errs.append(np.max(abs(v['arows']-old)/(1+abs(old))))
    data={k:np.concatenate([p[k] for p in allp]) for k in allp[0]}
    a,b=extract(data,'a'),extract(data,'b')
    ca=apply(a['rows'],controls(a,'mix'),F['B'])
    cb=apply(b['rows'],controls(b,'mix'),F['B'])
    c,d=F['base_source'],F['candidate_source']
    def inc(x,y):
        va=c@x@c;vb=d@y@d
        def e(v):return (v[:,1]+3.5*v[:,0])/v[:,0].mean()
        return np.std(e(vb)-e(va))
    print(L, 'times',data['cpu'].reshape(-1,4).sum(0),max(errs),inc(a['rows'],b['rows']),inc(ca,cb),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='dev':trial(int(sys.argv[2]))
    elif sys.argv[1]=='prep':prep(int(sys.argv[2]))
    else:deploy(*map(int,sys.argv[1:]))
