from pathlib import Path
import numpy as np
base = Path(__file__).resolve().parent
def collect(tag):
 sphere=tag=='s300'
 d=base/'output'/tag
 def trace(name):
  paths=sorted(base.glob(name))
  streams=[dict(np.load(p)) for p in paths]
  assert len(set(int(s['seed']) for s in streams))==len(paths)
  return np.concatenate([s['data'][:,0] for s in streams])
 z=trace('auxiliary/work/cert/out/run67trace300_*.npz') if sphere else trace('torus/out/run67loop200_*.npz')*np.exp(2.64*(.835-.825))
 dz=trace('auxiliary/work/cert/out/run67corr300_*.npz') if sphere else []
 w=np.stack([np.load(d/f'v{j}.npz')['mom'] for j in range(len(list(d.glob('v*.npz'))))])
 p=np.stack([np.load(d/f'p{j}.npy') for j in range(len(list(d.glob('p[0-9]*.npy'))))])
 np.savez(d/'fidelity.npz',Z=z,dZ=dz,moments=w,paths=p)

collect('s300')
