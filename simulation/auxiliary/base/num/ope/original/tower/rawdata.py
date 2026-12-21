from pathlib import Path
import os, sys, hashlib, shutil
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'crossover/direct'))
import drawenergy as de
import numpy as np
cache=Path(os.environ.get('TOWER_RAW','/tmp/towerdraw'))
def regenerate(tag):
 de.tmp=cache
 de.out=base/'draw'
 de.generate(tag)
 check(tag)
def check(tag):
 l=int(.12*int(tag[1:])); file=f'samples_L{l}.npy'
 p=next(d/tag/file for d in [cache,base.parent/'parked',Path('/tmp/freshenergy')] if (d/tag/file).exists())
 r=de.load(base.parent/'crossover/direct/data'/tag/'receipt.json')
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==r['files'][str(l)]['sha256']
 return np.load(p,mmap_mode='r').reshape(-1,2,2,(l+1)**2)
if __name__=='__main__':
 for tag in sys.argv[1:]:regenerate(tag)
