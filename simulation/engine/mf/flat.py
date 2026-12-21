from pathlib import Path
import sys,os
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'torus'))
from quality import *
from types import SimpleNamespace
mt=SimpleNamespace()
class Basis:
 def __init__(self,rank=20,full=22):
    self.m=m=Model(200,24)
    self.delta,self.pole,self.ek=high(m)
    self.low=Model(200);self.flow=Flow(self.low,read(200,0))
    self.which=m.ix[:25,:25].ravel()[self.low.order]
 def source(self,seed,B,extra=.13):
    rng=np.random.default_rng(seed)
    y,ll=self.flow.draw(rng,B,22,5.,extra)
    x=rng.standard_normal((B,self.m.n))/np.sqrt(2*self.m.a)
    x[:,self.which]=y
    return x,ll
