import os,sys,hashlib,json,time,multiprocessing as mp
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'mf'),str(root/'src')]
TAG='t200'
Kvals=range(13,18)
M=0.21726925184486162
Mse=0.0005448292946280002
JOBS=int(os.getenv("WORKERS","9"))
CUTOFF=24
NV=96
RAD=2.0
REAL=2401
TRAINOFF=98561000
NS=0x1DC313AC
def trseed(i):return 1420000000+200*10000+TRAINOFF+i
def key(r,stage,j):return NS,ord('t'),200,r,stage,j
def save(path,**kw):
 path=Path(path);tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as fh:np.savez(fh,**kw)
 tmp.replace(path)
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def log(*a):print(round(time.time(),3),*a,flush=True)
def model():
 import calculate as a
 os.chdir(root/'mf')
 a.setup(TAG,CUTOFF)
 m=a.m
 m.mass=M;m.r=M+58*m.dr
 assert m.n==REAL and a.sz==253 and m.W==CUTOFF and m.R==RAD and a.flat.m is m
 log('AFTER PARAMETER SET',m.mass,m.r,'modes',m.n,'driven',a.flat.mt.b.flow.n)
 return a
