from pathlib import Path
import sys,os,json,time
path=Path(__file__).resolve().parent
sys.path.insert(0,str(path.parent))
from rawdata import check,de,np
from angular import Angular
from drawenergy import Nested,load,write,anchor,rat
from core import kernel
def source(i,which='common'):
 if which=='common':return load(path.parent/f'ground/state{i}.json')
 if which=='base':
  if i==225:return load(de.out/'state225.json')
  u=de.baseline(i);u['t'][:8]=[0.]*8
  return u
 return load(which)
if __name__=='__main__':
 K=kernel(anchor(100))
 for limit in [2,3,4]:
  start=time.time()
  a=Angular(K,limit)
  print('angle',limit,a.channels,a.dim,len(a.mons),time.time()-start)
  w=a.run(np.random.randn(64,K.m.n))
  print('done',time.time()-start,w['N'][0,:5])
