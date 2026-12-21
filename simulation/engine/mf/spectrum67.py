"""Independent training and measurement of graded Ritz spaces for the two geometries."""
import os,sys,math,time,numpy as np, csv
from pathlib import Path
import scipy.linalg as la
import calculate as a
import gradefit as gf,levels21 as lv
from scalar import se as jack_se
import scalar
from highshift import shift
import multiprocessing as mp
def params(tag):
 global m,sp,of,kind,full,keys,rot,terms,sym,geo,R
 a.setup(tag,int(np.load('output/'+tag+'/new.npz')['L']))
 m=a.m;of=a.of;full=tag in ('s300','t200');geo=tag[0];R=a.R
 if geo=='s':
  sp=gf.Space(13)
  sp.sd=np.sqrt(.5/m.a[:100]);sp.lap=m.A[:100]/sp.sd**2
  if not full:sp.groups=sp.groups[:1]
  keys=gf.keys if full else ['00','01','10','11','20']
 else:
  D=lv.modes(13)
  lv.model=lambda n:(m.ix,m.w[:n],np.sqrt(.5/m.a[:n]))
  keys=[];terms={};rot={};sym={}
  for p in (lv.sectors if full else [(0,0)]):
   for r in [0,1]:
    key=str(p[0]*10+p[1])+str(r)
    keys.append(key)
    ts=tuple(t for t in D[p] if len(t)%2==r)
    perm={lv.key(t):i for i,t in enumerate(ts)}
    sy=[];rr=[]
    for g in lv.group:
     if lv.op(g,p)==p:sy.append(np.array([perm[lv.key(t)] for t in lv.transforms(ts,g)]))
     if lv.op(g,p) not in [lv.op(y,p) for y in rr] and lv.neg(lv.op(g,p)) not in [lv.op(y,p) for y in rr]:rr.append(g)
    terms[key]=ts;sym[key]=sy;rot[key]=[lv.transforms(ts,g) for g in rr]
def ttrain(key):
 x,h,w,e=tr
 M=0.
 for j in range(0,len(w),512):
  s=slice(j,j+512)
  P,D=lv.values(x[s],h[s],terms[key])
  M+=lv.matrices(P,D,w[s],e[s])
 A=sum(M[:,u][:,:,u] for u in sym[key])/len(sym[key])
 T,E,l=lv.fit(*A)
 return key,T
def strain():
 x,h,w,e=tr
 H={k:0. for k in keys}
 for j in range(0,len(w),256):
  s=slice(j,j+256)
  for k,Y,T in sp.vals(x[s],h[s],e[s]):
   if k not in keys:continue
   f=Y.reshape(-1,Y.shape[-1]);L=f.T*np.repeat(w[s]/Y.shape[1],Y.shape[1])
   H[k]+=np.stack([L@f,L@T.reshape(f.shape)])
 gf.keys=keys
 return gf.training(sp,H,13)
def train(n):
 global tr
 with np.load(of/'train.npz') as z:
  tr=[z[k] for k in ('x','h','w','e')]
 if geo=='s':B=strain()
 else:
  with mp.Pool(n) as p:B=dict(p.map(ttrain,keys))
 np.savez(of/'maps.npz',**B)
def load(i):
 s=[]
 for j in range(i*4,i*4+4):
  with np.load(of/f'v{j}.npz') as z:s.append([z[k] for k in ('x','h','w','e','V')])
 return list(map(np.concatenate,zip(*s)))
def measure(i):
 if (of/f'block{i}.npz').exists():return i
 x,h,w,e,V=load(i)
 e=e+dm*V
 mat={}
 if geo=='s':
  for k,Y,T in sp.vals(x,h,e):
   if k not in keys:continue
   b=(Y@B[k]).reshape(-1,8)
   if k=='00':even=b
   if k=='01':odd=b
   L=b.T*np.repeat(w/Y.shape[1],Y.shape[1])
   mat[k]=np.stack([L@b,L@(T@B[k]).reshape(b.shape),L@(b*V.repeat(Y.shape[1])[:,None])])
  mat['ins']=np.stack([(even.T*(w*x[:,0]))@odd,mat['00'][2],mat['01'][2]])
 else:
  for k in keys:
   M=0.
   for ts in rot[k]:
    P,D=lv.values(x,h,ts)
    U,Du=np.split(B[k].T@np.hstack((P,D)),2,axis=1)
    U,Du=np.ascontiguousarray(U),np.ascontiguousarray(Du)
    Y=U.view(float)
    M+=np.concatenate((lv.matrices(U,Du,w,e),((Y*(w*V).repeat(2))@Y.T)[None]))
   mat[k]=M/len(rot[k])
 mat['sample']=np.array([w.sum(),w@w,w@e,w.max()])
 np.savez(of/f'block{i}.npz',**mat)
 return i
def report(n):
 A=[dict(np.load(of/f'block{i}.npz')) for i in range(n)]
 arr={k:np.array([v[k] for v in A]) for k in A[0]}
 np.savez(of/'blocks.npz',**arr)
 w,w2,e,_=arr['sample'].sum(0)
 print('data',n*512,'ESS',w*w/w2,'peak',arr['sample'][:,3].max()/w,'energy',e/w)
 Y=np.stack([arr[k][:,:2] for k in keys],axis=1)
 if geo=='s' and full:
  I=scalar.statistics(Y,arr['ins'])
  for k,v in I.items():print(k,v[0],jack_se(v))
  np.savez(of/'scalars.npz',**I)
 Y=scalar.jack(Y)
 S,H=Y[:,:,0],Y[:,:,1]
 Z=np.linalg.inv(np.linalg.cholesky(S))
 A=Z@H@Z.swapaxes(-1,-2)
 E=np.linalg.eigvalsh(.5*(A+A.swapaxes(-1,-2)))
 G=E-E[:,0,0,None,None]
 print('gaps, raw',G[0,1,0],G[0,0,1],G[0,0,1]/G[0,1,0])
 forR=3*G/G[:,4,0,None,None] if geo=='s' else G/G[:,1,0,None,None]
 if geo=='s':print('spacing',forR[0,3,0]-forR[0,1,0])
 np.savez(of/'gaps.npz',gaps=G,scaled=forR,keys=keys)
if __name__=='__main__':
 tag=sys.argv[1];n=int(sys.argv[2]);workers=int(sys.argv[3]);t=time.time()
 params(tag)
 dm=shift(geo,R,m.L);print("delta",dm)
 if not (of/'maps.npz').exists():train(workers)
 B=dict(np.load(of/'maps.npz'));print(tag,'training done',time.time()-t)
 if n:
  assert n%4==0
  with mp.Pool(workers) as p:
   for i,k in enumerate(p.imap_unordered(measure,range(n//4))):
    if i%8==0:print(tag,'Ritz blocks',i+1,round(time.time()-t,1))
  report(n//4)
