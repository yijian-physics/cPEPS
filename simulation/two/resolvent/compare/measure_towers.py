"""Grade-matched variational calculation. Constrain the even scalar vacuum before training and on every validation fold."""
from gradefit import *
import graded
from report import get
here=Path(__file__).resolve().parent
dest=here/'data';tmp=here/'cache'
grades=(10,11,12,13)
def field(j):
    with np.load(tmp/f'field{j}.npz') as a:return dict(a)
def train(j):
    x=field(j);x.pop('V')
    return graded.block(**x)
def constrained(agg,g):
    # Change basis to remove the constant in the training metric before diagonalization.
    ii=np.flatnonzero(graded.space.cost['00']<=g);assert ii[0]==0
    L=len(graded.space.cost['00']);B=np.eye(L)[:,ii[1:]]
    S,H,_=agg['00'];B[0]=-S[0,ii[1:]]/S[0,0]
    s=B.T@S@B
    d=1/np.sqrt(np.diag(s));a,w=la.eigh(d[:,None]*s*d)
    assert np.min(a)>np.max(a)*1.e-9
    R=B@(w*d[:,None]/np.sqrt(a))
    e,v=la.eig(R.T@H@R)
    X=[]
    for i in np.argsort(e.real):
        if e[i].imag<0:continue
        X.append(v[:,i].real)
        if e[i].imag>0:X.append(v[:,i].imag)
        if len(X)>=7:break
    return np.column_stack([np.eye(L)[:,0],R@np.array(X[:7]).T])
def setup():
    global trans,ref
    trans=dict(np.load(dest/'operators.npz'))
    ref={g:get(f'operators_{g}') for g in grades}
def fit(n,workers):
    agg={k:0. for k in keys};t=time.time()
    with Pool(workers) as p:
        for j,y in enumerate(p.imap(train,range(-1,-n-1,-1))):
            for k in keys:agg[k]+=y[k]
            if (j+1)%32==0:print('train',j+1,round(time.time()-t,1),flush=True)
    out={}
    for g in grades:
        coef=training(graded.space,agg,g)
        for k in keys:out[f'{g}_{k}']=coef[k]
        out[f'{g}_pin']=constrained(agg,g)
    np.savez_compressed(dest/'operators.npz',**out)
    d=agg['00'][0];print('training vacuum energy',agg['00'][1][0,0]/d[0,0])
    np.savez_compressed(dest/'training.npz',**agg)
def reduced(f,h,w):
    n=f.shape[1];W=(w/n).repeat(n)[:,None]
    f=f.reshape(-1,8);h=h.reshape(-1,8)
    return np.stack([f.T@(W*f),f.T@(W*h)])
def insert(y,z,w,x,V):
    return np.stack([y.T@((w*V)[:,None]*y),z.T@((w*V)[:,None]*z),y.T@((w*x[:,0])[:,None]*z)])
def measure(j):
    row=field(j);x,h,e,w,V=[row[k] for k in ['x','h','e','w','V']]
    data=np.empty((len(grades),15,2,8,8));ins=[];forms={}
    for k,f,t in graded.space.vals(x,h,e):
        if k=='00':assert np.array_equal(f[:,0,0],np.ones(len(x)))
        for a,g in enumerate(grades):
            ix=2*int(k[0])+int(k[1])
            for tag,i in ([(k,ix),('pin',14)] if k=='00' else [(k,ix)]):
                R=trans[f'{g}_{tag}']
                y=f@R;d=t@R
                data[a,i]=reduced(y,d,w)
                if i in (0,1,14):forms[a,i]=y[:,0,:]
    for a,g in enumerate(grades):
        ins.append([insert(forms[a,i],forms[a,1],w,x,V) for i in (0,14)])
    return data,np.array(ins),np.array([w.sum(),w@w,w.max(),w@e,w@e**2,w@V])
def old(j):
    a=field(j);x=a['x'];V=a['V'];w=np.load(tmp/f'old{j}.npz')['w']
    vals={}
    for k,f,t in graded.space.vals(x,a['h'],a['e']):
        if k in ('00','01'):vals[k]=f[:,0,:]
        if len(vals)==2:break
    mats=[];grams=[]
    for g in grades:
        y,z=[vals[k]@ref[g][k] for k in ('00','01')]
        mats.append(insert(y,z,w,x,V))
        grams.append([y.T@(w[:,None]*y),z.T@(w[:,None]*z)])
    return np.array(mats),np.array(grams)
def run(mode,n,workers):
    graded.init(13)
    if mode=='fit':
        graded.verify();fit(n,workers);return
    setup();t=time.time();acc=[]
    with Pool(workers) as pool:
        for j,r in enumerate(pool.imap(old if mode=='old' else measure,range(n))):
            acc.append(r)
            if (j+1)%64==0:print(mode,j+1,round(time.time()-t,1),flush=True)
    if mode=='old':
        ins,grams=map(np.stack,zip(*acc)); r=get('angular')
        np.testing.assert_allclose(r['data'][:,:,:2,0],grams,rtol=1.e-8,atol=1.e-11)
        np.savez_compressed(dest/'reference.npz',mat=r['data'][:,:,:,:2],ins=ins)
    else:
        mat,ins,stats=map(np.stack,zip(*acc))
        np.testing.assert_allclose(mat[:,3,14,0,0,0],stats[:,0])
        np.testing.assert_allclose(mat[:,3,14,1,0,0],stats[:,3])
        np.savez_compressed(dest/f'{mode}.npz',mat=mat,ins=ins,stats=stats)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
