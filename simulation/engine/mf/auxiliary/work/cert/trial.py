import numpy as np, os,sys,json,time,hashlib
from bulk import Bulk
from pathlib import Path
root=Path(__file__).parent.resolve()
def save(path,**kw):
    f=str(path)+'.tmp.npz'
    np.savez(f,**kw)
    os.replace(f,path)
class Model:
    def __init__(self,id,L=None,source=None):
        self.id=id
        m=self.src=dict(np.load(root/f'inputs/s{id}.npz')) if source is None else source
        self.R=float(m['R'])
        self.r=float(m['physical_r'])
        if L is None:L=int(m['L'])
        self.L=L;self.b=Bulk(self.R,L,self.r);self.n=self.b.n
        self.l=np.floor(np.sqrt(np.arange(self.n))).astype(int)
        self.a=self.b.alpha0;self.w=self.b.omega;self.A=self.b.A
        self.area=self.b.area
        if source is None:assert np.isclose(self.r,float(m['mass']+58*m['dr']),rtol=1e-14)
    def draw(self,rng,n):
        return rng.standard_normal((n,self.n))/np.sqrt(2*self.a)
