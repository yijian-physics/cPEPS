from pathlib import Path
import os,sys,json,time
for a in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[a]='1'
here=Path(__file__).resolve().parent
root=here.parent
for p in ['tower/spectrum','tower/ground','tower','crossover/direct']:sys.path.insert(0,str(root/p))
from rawdata import np,de
from drawenergy import rat,sg,anchor,load,write,Nested
core=rat.core
out=here/'run'
raw=Path(os.environ.get('PAPER_CACHE','/tmp/rawpaper'))
raw.mkdir(parents=True,exist_ok=True)
