from pathlib import Path
import os,sys,json,time,hashlib
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
root=Path(__file__).resolve().parent
ope=Path(os.environ.get('NUM_OPE',root.parent/'num/ope')).resolve()
tmp=Path(os.environ.get('REPLAY_DIR',root/'scratch'))
tmp.mkdir(exist_ok=True,parents=True)
out=Path(os.environ.get('REPLAY_OUTPUT',root/'run'))
out.mkdir(parents=True,exist_ok=True)
os.environ['VAL_SRC']=str(ope/'original')
os.environ['PAPER_CACHE']=str(tmp)
sys.path.insert(0,str(ope))
import fresh as f
import numpy as np
def report(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
def save(p,x):
 f.write(p.with_suffix('.tmp'),x);p.with_suffix('.tmp').replace(p)
def par(i):return f.load(root/'params'/f'p{i}.json')
