"""Independent training replication and larger held-out run with the frozen coefficients."""
import measure_towers as mt
from measure_towers import keys,grades,graded,tmp,dest,np,Pool,time,training,constrained,sys
def refit(workers):
    agg={k:0. for k in keys};t=time.time()
    with Pool(workers) as p:
        for j,y in enumerate(p.imap(mt.train,range(-129,-641,-1))):
            for k in keys:agg[k]+=y[k]
            if (j+1)%64==0:print('refit',j+1,round(time.time()-t,1),flush=True)
    g=13;coef=training(graded.space,agg,g)
    out={f'{g}_{k}':coef[k] for k in keys}
    out[f'{g}_pin']=constrained(agg,g)
    np.savez_compressed(dest/'alt_operators.npz',**out)
def extended(j):
    # All 4 grades of main fit. With the 512-block second training, evaluate G=13 only.
    row=mt.field(j);x,h,e,w,V=[row[k] for k in ['x','h','e','w','V']]
    data=np.empty((len(sets),15,2,8,8));ins=[];forms={}
    for k,f,t in graded.space.vals(x,h,e):
        if k=='00':assert np.array_equal(f[:,0,0],np.ones(len(x)))
        for a,(g,co) in enumerate(sets):
            ix=2*int(k[0])+int(k[1])
            for tag,i in ([(k,ix),('pin',14)] if k=='00' else [(k,ix)]):
                R=co[f'{g}_{tag}']
                y=f@R;d=t@R
                data[a,i]=mt.reduced(y,d,w)
                if i in (0,1,14):forms[a,i]=y[:,0,:]
    for a in range(len(sets)):
        ins.append([mt.insert(forms[a,i],forms[a,1],w,x,V) for i in (0,14)])
    return data,np.array(ins),np.array([w.sum(),w@w,w.max(),w@e,w@e**2,w@V]),np.stack([w@forms[a,0] for a in range(len(sets))])
def each(i):
    q=[extended(j) for j in range(4*i,4*i+4)]
    a=[np.sum(v,axis=0) for v in zip(*q)]
    a[2][2]=max(y[2][2] for y in q)
    return a
def compute(key,workers,start,end):
    global sets
    sets=[]
    if key=='extended':
        op=dict(np.load(dest/'operators.npz'))
        sets.extend((g,op) for g in grades)
    if key=='replicate':sets.append((13,dict(np.load(dest/'alt_operators.npz'))))
    assert len(sets)>0
    t=time.time();acc=[]
    with Pool(workers) as pool:
        for j,r in enumerate(pool.imap(each,range(start,end))):
            acc.append(r)
            if (j+1)%32==0:print(key,j+1,round(time.time()-t,1),flush=True)
    mat,ins,stats,cross=map(np.stack,zip(*acc))
    np.testing.assert_allclose(mat[:,0,14,0,0,0],stats[:,0])
    np.testing.assert_allclose(mat[:,0,14,1,0,0],stats[:,3])
    np.savez_compressed(dest/f'{key}_{start}.npz',mat=mat,ins=ins,stats=stats,cross=cross)
if __name__=='__main__':
    graded.init(13)
    if sys.argv[1]=='refit':refit(int(sys.argv[2]))
    else:compute(sys.argv[1],*map(int,sys.argv[2:]))
