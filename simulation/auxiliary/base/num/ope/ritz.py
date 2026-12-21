"""Common jackknife of the eigenproblems, tuning, operator transitions and ratios."""
from odd_ritz import projection,replicas,cov
import numpy as np,sys,json,csv
from scipy.linalg import eigh
from pathlib import Path
here=Path(__file__).resolve().parent
data=here/'data'
out=here/'results';out.mkdir(exist_ok=True)
radii=list(range(100,301,25))
ds,de=.518148806,1.41262528
ct=.946538675
k0=4*(5-de)*(3-de)/(5*de*(de+2))
k2=8*(5-de)/(35*(de+2));k4=4/105
refs=dict(ds=ds,de=de,dratio=de/ds,us=1.,ue=1.,ssV=1.05185373,ssZ=1.05185373,eeV=1.53244304,
 ratio=1.53244304/1.05185373,ee_sub=1.53244304,tte_sub=.95331513,ee_ratio=1.53244304,
 tte=.95331513,h0=k0*.95331513,h2=k2*.95331513,h4=k4*.95331513,
 h20=k2/k0,h40=k4/k0,fssT=np.sqrt(3/8/ct)*ds,feeT=np.sqrt(3/8/ct)*de,ward=1.,
 cTs=ct,cTe=ct,ssZ_raw=1.05185373,Ds=1-de*(3-de)/(6*ds),De=1-(3-de)/6)
def unpack(p):
 n=round((np.sqrt(1+8*p.shape[-1])-1)/2);a=np.empty(p.shape[:-1]+(n,n))
 i,j=np.tril_indices(n);a[...,i,j]=a[...,j,i]=p
 return a
def sub(a,n,m):return a[...,:n,:m]
def load(i,cut=3,block=1,part=0):
 d=np.load(data/f'blocks{i}.npz')
 ch=json.loads(str(d['channels']))
 if cut==43 and not any(len(v)==3 for v in ch['0']):return
 pref='p' if 'p00' in d and cut<10 else 'b'
 width=[sum(len(a)<=1 or (len(a)==2 and max(a)<=cut%10) or (len(a)==3 and cut>10) for a in ch[str(j)])*7 for j in range(3)]
 def rep(a):
  if part=='initial':a=a[:64]
  elif part=='confirmation':a=a[64:]
  elif part:a=np.split(a,2)[part-1]
  return replicas(a,block)
 B={};x={}
 for k in ('00','01','11','10','20','21'):
  n=width[int(k[0])];B[k]=rep(sub(unpack(d[pref+k]),n,n))
 n,m=width[0],width[2]
 if 'A' in d:
  A=rep(sub(d['A'],n,n))
  X,Y=projection(ch['0'][:n//7],float(d['omega']))
  x['raw']=A[:,2]
  x['Z']=A[:,2]+.5*((B['00'][:,0]-A[:,0])@X+Y.T@(B['01'][:,0]-A[:,1]))
  if 'T' in d:x['T']=rep(sub(d['T'],m,n))
 if 'h2' in d:
  for z in ('h2','h4'):x[z]=rep(sub(unpack(d[z]),m,m))
 return float(d['m']),B,x
def eig(B,t,n):
 sol=[eigh(H+u*V,N,subset_by_index=(0,n-1),check_finite=False) for (N,H,V),u in zip(B,t)]
 U=np.stack([a[1] for a in sol])
 return np.stack([a[0] for a in sol]),U,U.transpose(0,2,1)@B[:,2]@U
def root(B,dm):
 t=dm.copy()
 for it in range(8):
  f=0.;df=0.
  for k,s in [('11',3),('01',-3),('20',-1),('00',1)]:
   w,_,m=eig(B[k],t,1)
   f+=s*w[:,0];df+=s*m[:,0,0]
  if np.max(abs(f))<1.e-10:return t
  assert np.all(df<0)
  t=t-f/df
 raise ValueError('root')
def observables(B,x,t):
 E={};U={};M={}
 for k in B:E[k],U[k],M[k]=eig(B[k],t,3 if k=='00' else 2 if k=='01' else 1)
 def gap(k,j=0):return E[k][:,j]-E['00'][:,0]
 g=gap('20')/3
 s=gap('01')/g;e=gap('00',1)/g
 a=abs(M['00'][:,0,1])
 def probe(k,j=0):return (M[k][:,j,j]-M['00'][:,0,0])/a
 S=probe('01');F=probe('00',1);H=probe('20')
 r=dict(ds=s,de=e,us=gap('11')/g-s,ue=gap('10')/g-e,split=(gap('21')-gap('01',1))/g,
  dratio=e/s,ssV=S,eeV=F,h0=H,tte=H/k0,A=a,ratio=F/S,Ds=probe('11')/S,De=probe('10')/F,
  sigma_gap=s*g,epsilon_gap=e*g,unit=g,vac=E['00'][:,0])
 def bil(u,A,v):return np.einsum('bi,bij,bj->b',u,A,v)
 T=U['20'][:,:,0]
 if 'h2' in x:
  for k in ['h2','h4']:r[k]=bil(T,x[k],T)/a;r[k+'0']=r[k]/H
 if 'Z' in x:
  u=U['01'][:,:,0];v=U['00'][:,:,0];w=U['00'][:,:,1]
  D=abs(bil(v,x['Z'],u));z=abs(bil(w,x['Z'],u))/D
  raw=abs(bil(w,x['raw'],u)/bil(v,x['raw'],u))
  r.update(ssZ=z,ssZ_raw=raw,Zden=D,diff=z-S,ee_sub=F+(z-S)*e/s,tte_sub=(H+(z-S)*3/s)/k0,ee_ratio=z*F/S)
  if 'T' in x:
   q=np.sqrt(15/8)
   st=q*abs(bil(T,x['T'][:,0],u))/D
   et=q*abs(bil(T,x['T'][:,1],w))/a
   r.update(fssT=st,feeT=et,ward=st*e/(et*s),cTs=.375*(s/st)**2,cTe=.375*(e/et)**2)
 return r
def analyze(i,cut=3,block=1,part=0,modes=('fixed','step','old')):
 v=load(i,cut,block,part)
 if not v:return {}
 m,B,x=v
 R=i/100;dm=np.full(len(B['00']),.391+.153/R**2-m)
 mm={'fixed':dm,'old':np.full_like(dm,.405+.101/R**2-m)}
 if 'step' in modes:mm['step']=root(B,dm)
 d={}
 for law in modes:
  t=mm[law]
  r=observables(B,x,t);r['mass']=m+t
  if law=='step':np.testing.assert_allclose(r['us'],1,atol=1.e-8)
  d[law]=r
 return d
def stat(x):
 y=x[1:];return [x[0],y.std()*np.sqrt(len(y)-1),(y.mean()-x[0])*(len(y)-1)]
def main(ids):
 rows=[];covs={};rep={}
 for i in ids:
  for cut in (3,2,43):
   est=analyze(i,cut)
   for law,r in est.items():
    k=f'i{i}_c{cut}_{law}'
    rep[k]=np.array(list(r.values()));rep[k+'_keys']=list(r)
    for key,x in r.items():
     a,b,c=stat(x);ref=refs.get(key)
     rows.append([i/100,cut,law,key,a,b,c,ref,100*(a/ref-1) if ref else None])
    if cut==3 and law!='old':
     print(k,' '.join('%s %.5f(%d)'%(z,r[z][0],round(stat(r[z])[1]*1e5)) for z in ('ds','de','ssV','eeV','ssZ','fssT','feeT','h0','ue') if z in r),flush=True)
 with open(out/'finite.csv','w') as f:
  wr=csv.writer(f);wr.writerow('R cut mass observable value se jk_bias benchmark percent'.split());wr.writerows(rows)
 np.savez_compressed(out/'jk.npz',**rep)
if __name__=='__main__':main(list(map(int,sys.argv[1:])) or radii)
