"""Fresh, coupled, fixed Hamiltonian runs. All measurements stay separate from proposal adaptation."""
from pathlib import Path
import os,time,shutil,sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'phases'))
from cache import *
import sampling.generate as sg
tmp=Path(os.getenv('SMALL_CACHE','/dev/shm/small'))
configs={'10':(1,[8,10,12]),'15':(1.5,[9,12,15]),'25':(2.5,[15,20,25]),'35':(3.5,[21,28]),'30':(3,[18,24]),'20':(2,[16,20,24]),'40':(4,[24,32])}
def draw(name):
 group=name[0]; code=name[1:];r,ls=configs[code]
 dest=base/'runs'/name;dest.mkdir(exist_ok=True)
 seed={'a':20511230,'v':30511230,'w':40511230,'t':50511230,'u':60511230}[group]+int(code)
 if group=='a' and code in ['30','20']:ls=ls[1:]
 st=[state(r,l) for l in ls]
 n=2048 if group=='a' else 3072
 folder=tmp/name
 rec=sg.generate(st,folder,seed,n,384)
 for f in ('receipt.json','MANIFEST.json','progress.json'):shutil.copyfile(folder/f,dest/f)
 for l,s in zip(ls,st):
  zfile=folder/f'samples_L{l}.npy'
  z=np.load(zfile,mmap_mode='r').reshape(-1,2,2,(l+1)**2)
  c=Cache(r,l,z,st=s,batch=32 if l<=20 else 16)
  out=tmp/f'{name}_{l}';out.mkdir(exist_ok=True)
  for k,v in c.arr.items():np.save(out/k,v)
  write(out/'ok',dict(n=len(z),meta=c.meta))
  del c,z
  if os.getenv('KEEP_NEW_RAW','0')=='0':zfile.unlink()
 print('done',name,flush=True)
def restore(r,l,g):
 if g in ('old','d'):
  return get(int(r),l,'a' if g=='old' else 'd')
 f=tmp/f'{g}{int(10*r)}_{l}'
 if not (f/'ok').is_file():f=Path('/tmp/scan')/f.name
 if not (f/'ok').is_file():raise FileNotFoundError(f)
 c=Cache(r,l,np.zeros((1,2,2,(l+1)**2)))
 for k in c.arr:c.arr[k]=np.load(f/f'{k}.npy',mmap_mode='r')
 c.n=len(c.arr['q'])
 return c
if __name__=='__main__':
 for name in sys.argv[1:]:draw(name)
