import os,sys,time,json
from estimator import np,Kernel,load,here,Path
scratch=Path(os.environ.get('SPHERE_CACHE',here.parents[1]/'temp')).resolve()
scratch.mkdir(exist_ok=True)
def run(L,beg,end):
    t=time.process_time()
    k=Kernel(L)
    for i,(r,o) in enumerate(load(L,beg,end),beg):
        p=scratch/f'dev_{L}_{i:02d}.npz'
        if p.exists():continue
        v=k.compute(r)
        err=np.max(abs(v['rows']-o)/(1+abs(o)))
        if err>1e-8:raise ValueError(err)
        q=k.compute(r[:4],256)
        quad={key:np.max(abs(q[key]-v[key][:4])/(1+abs(q[key]))) for key in ['rows','cv','strong','pair']}
        if i==beg:print('check',L,i,err,quad,v['bound'],time.process_time()-t,flush=True)
        np.savez(p,**v,original_error=err,quad=np.array(list(quad.values())),cpu=(time.process_time()-t))
        t=time.process_time()
if __name__=='__main__':run(*map(int,sys.argv[1:]))
