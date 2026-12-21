"""Independent proposal blocks for testing compression of the R=3 vacuum."""
from state import *
dest=here/'simple/cache'
def sample(j):
 if j<0:
    x=m.draw(np.random.default_rng(372507701-j),128)
    ll=np.zeros(128)
 else:
    x,ll=source(617700+j,m)
 return x,ll
def generate(j):
 p=dest/f'block{j}.npz'
 if p.exists():return
 x,ll=sample(j)
 ref=v.U(x)
 q=np.add.reduceat(x*x,np.arange(m.L+1)**2,axis=1)-(2*np.arange(m.L+1)+1)*.5/m.a[np.arange(m.L+1)**2]
 V=m.b.energy(x)
 np.savez(p,ll=ll,ref=ref,q=q,V=V)
 return j,round(np.exp(ll-2*ref).mean(),4)
if __name__=='__main__':
 v=Ground('energy112');m=v.m;dest.mkdir(exist_ok=True)
 parallel(generate,range(*map(int,sys.argv[1:])),8)
