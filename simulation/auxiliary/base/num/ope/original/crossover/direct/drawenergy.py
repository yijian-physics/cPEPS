from pathlib import Path
import os,sys,hashlib,time,json,shutil
here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/'advance'))
from relax import *
out=here/'data'; out.mkdir(exist_ok=True)
tmp=Path(os.environ.get('MATCH_TMP','/tmp/freshenergy'))
def baseline(i):
 return load(params/f'p{i}_{int(.12*i)}.json')['trial']['more']
def anchor(i):
 l=int(.12*i)
 if i==225:
  e=np.mean([baseline(k)['theta'] for k in [200,250]],axis=0).tolist()
 else:
  b=baseline(i)
  assert b['valid']
  e=b['theta']
 return set_theta(state(i/100,l),e)
def generate(tag):
 i=int(tag[1:]);v=tag[0];l=int(.12*i)
 n={'a':2048,'b':4096,'c':4096,'d':4096,'e':4096,'f':4096}[v]
 file=out/tag; file.mkdir(exist_ok=True)
 st=anchor(i)
 tic=time.perf_counter()
 rec=sg.generate([st],tmp/tag,131104000+i+1000*(ord(v)-97),n,384)
 for f in ('MANIFEST.json','progress.json','receipt.json'):shutil.copyfile(tmp/tag/f,file/f)
 print('sample',tag,rec['cpu_seconds'],time.perf_counter()-tic,flush=True)
def get(tag):
 i=int(tag[1:]);l=int(.12*i)
 p=tmp/tag/f'samples_L{l}.npy'
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==load(out/tag/'receipt.json')['files'][str(l)]['sha256']
 return np.load(p,mmap_mode='r').reshape(-1,2,2,(l+1)**2)
if __name__=='__main__':
 for t in sys.argv[1:]:generate(t)
