import numpy as np
from pathlib import Path
import sys,time
import spectrum67 as sp
path=Path('../calc')
keys=['00','01','11','20','10']
pairs=['oono','onnn','nonn','ooon','oonn']
def cross(j):
 a=np.load(path/'pair'/f'{j}.npz');b=np.load(path/'legacy'/f'{j}.npz')
 x=a['x'];V=a['V'];ll=a['ll'];out={};F={};H={}
 for vac,y in [('o',b),('n',a)]:
  h=y['h'];e=y['e'];u=y['u'];r=np.exp(.5*ll-u)[:,None,None]
  for k,f,t in sp.sp.vals(x,h,e):
   if k not in keys:continue
   L=2+(k=='00')
   F[vac+'n'+k]=r*(f@B[k][:,:L]);H[vac+'n'+k]=r*(t@B[k][:,:L])
   F[vac+'o'+k]=r*b['f'+k];H[vac+'o'+k]=r*b[vac+k]
 for p in pairs:
  for k in keys:
   l=p[:2]+k;q=p[2:]+k
   def prod(f,h):return np.einsum('bmi,bmj->ij',f,h)/f.shape[1]
   out[p+k]=np.stack([prod(F[l],F[q]),prod(H[l],F[q])-prod(F[l],H[q])])
 np.savez(path/'mixed'/f'{j}.npz',**out)
if __name__=='__main__':
 (path/'mixed').mkdir(exist_ok=True)
 sp.params('s300');sp.sp.groups=sp.sp.groups[:1];B=dict(np.load(sp.of/'maps.npz'))
 for j in range(int(sys.argv[1])):
  if not (path/'mixed'/f'{j}.npz').exists() and (path/'legacy'/f'{j}.npz').exists():cross(j)
