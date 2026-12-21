"""Compute Wick ordered quadratic and quartic features on the saved proposals."""
from state import *
from extend import Bulk
import draw
from functools import lru_cache
from pathlib import Path
base=Path(__file__).resolve().parent
weights,times=np.loadtxt(base/'nodes.txt').T
shifts=np.array([0,2,4,8,16])
names=['Q0','Q1','Q2','Q3','Q4','local','leg','heat','R0','R2','R4','R8','R16']
@lru_cache(None)
def bulk(L):return Bulk(3.,L,0.,24.)
def init():
 global m,rad,obs
 draw.m=m=physical()
 rad=m.b.F[None,:]**2*(.5/m.w[None,:])**np.arange(5)[:,None]
 obs=[]
 for t,p in [(0,0),(0,.25),(.125,0)]+[(t,0) for t in times]:
    L=wavenumber2(t,shell(m)[1],72,24)
    op=bulk(L);a=op.n
    s=np.exp(-t*(m.w[:a]-.5))*(.5/m.w[:a])**p
    f2=(s*op.F)**2
    c=(.5*f2/m.a[:a]).sum()/m.area;d=(f2*m.A[:a]).sum()/m.area
    obs.append((a,op,s,f2,c,d))
def parts(x,q,deriv=True):
    B=len(x);N=len(names);sel=np.arange(73)**2
    out=np.zeros((B,N));out[:,:5]=q@rad[:,sel].T
    lap=np.zeros_like(out);X2=x*x
    if deriv:
        Z=np.zeros((B,N,m.n));Z[:,:5,:]=x[:,None,:]*(2*np.sqrt(m.A)*rad)[None,:,:]
        lap[:,:5]=(-2*m.w[sel]*q)@rad[:,sel].T
    verts=[]
    for k,(a,op,s,f2,c,d) in enumerate(obs):
        y=x[:,:a]*s
        if deriv: v,g=op(y)
        else:v=op.energy(y)
        diff=op.wick-c;square=X2[:,:a]@f2-m.area*c
        v+=6*diff*square-3*diff**2*m.area
        if k<3: idx=slice(5+k,6+k); co=np.ones(1)
        else:
            idx=slice(8,None);co=weights[k-3]*np.exp(-times[k-3]*(shifts+2))
            verts.append(v)
        out[:,idx]+=v[:,None]*co
        if deriv:
            g*=s;g+=12*diff*x[:,:a]*f2
            h=6*d*square-np.einsum('ij,ij,j->i',g,x[:,:a],m.w[:a])
            lap[:,idx]+=h[:,None]*co
            g*=np.sqrt(m.A[:a])
            for i,w in enumerate(co):Z[:,idx.start+i,:a]+=g*w
    data=dict(F=out,K=np.array(verts).T)
    if deriv:data.update(D=lap,H=Z@Z.swapaxes(1,2))
    return data
def generate(j):
 p=draw.dest/f'f{j}.npz'
 if p.exists():return
 x,ll=draw.sample(j)
 sel=np.arange(73)**2
 q=np.add.reduceat(x*x,sel,axis=1)-(2*np.arange(73)+1)*.5/m.a[sel]
 deriv=(j>=0 and (j<64 or 96<=j<160))
 a=parts(x,q,deriv)
 V=m.b.energy(x)
 assert np.max(abs(V-.5*m.r*a['F'][:,0]-58/24*a['F'][:,5]))<1.e-9
 np.savez(p,ll=ll,**a)
 return j
if __name__=='__main__':
 init()
 parallel(generate,range(*map(int,sys.argv[2:])),int(sys.argv[1]))
