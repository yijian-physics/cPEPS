import os,sys,time,hashlib,json,math
from pathlib import Path
import numpy as np
import multiprocessing as mp
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'mf'),str(ROOT/'src')]
TAG='s400'
L=72
JOBS=9
OFFSET=81000000
NS=0x7D413A29
KEYS=['00','01','11','20']
KLIST=[17,19,21]
def seed(r,stage,j):return (NS,ord('s'),400,r,stage,j)
def train_seed(i):return 632260300+300*1000+30000+20000000+400*10000+OFFSET+i
def save(name,**data):
 name=Path(name)
 tmp=name.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez(f,**data)
 tmp.replace(name)
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def log(*args):
 print(round(time.time(),3),*args,flush=True)
def dat(name,obj):
 (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
