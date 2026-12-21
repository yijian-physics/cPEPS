"""Recompute the sphere results from block statistics only (NumPy and SciPy)."""
import numpy as np, sys, os, math, json, hashlib,csv
from pathlib import Path
from scipy.stats import t as student
from scipy.optimize import brentq
here=Path(__file__).resolve().parent
out=here/'results';arch=here.parent/'archive';fn='energy112'
def get(key):
 a=dict(np.load(out/(fn+'_'+key+'.npz')))
 assert str(a.pop('sha'))==hashlib.sha256((out/(fn+'.npz')).read_bytes()).hexdigest()
 return a
def upper(y,x=None,alpha=.0025):
 n=len(y)
 if x is None:x=np.ones_like(y)
 t=student.isf(alpha,n-1);z=y.sum()/x.sum();s=np.std(y-z*x,ddof=1)/math.sqrt(n)/x.mean()
 assert x.mean()>t*x.std(ddof=1)/math.sqrt(n)
 def eq(k):
  u=y-k*x
  return u.mean()+t*u.std(ddof=1)/math.sqrt(n)
 if s==0:return np.r_[z,s,z]
 return np.r_[z,s,z+brentq(lambda v:eq(z+v*s),0,500)*s]
def table(file,records):
 with open(out/file,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def jack(b):
 total=b.sum(0);return np.concatenate((total[None],total-b),axis=0)
def se(x):
 return np.std(x[1:],axis=0)*np.sqrt(len(x)-2)
def groups(x):return x.reshape(-1,4,*x.shape[1:]).sum(1)
def measure_comb(d,wide=False):
 W=groups(d['W']) if not wide else d['W'];Y=groups(d['U']) if not wide else d['U']
 lim=upper(Y,W);q=d['W0'].sum()
 info=dict(n=128*len(d['W']),ess=W.sum()**2/d['W2'].sum(),max_weight=d['Wmax'].max()/W.sum(),guard_hits=d['n_guard'].sum(),min_guard_margin=d['margin'].min(),guard_mass=d['guard'].sum()/W.sum(),logpeak=d['peak'].max(),loss=(Y.sum()-d['first'].sum()**2/q)/W.sum(),centered=lim,peak_num=d['Umax'].max()/Y.sum(),halves=[y.sum()/x.sum() for y,x in zip(np.array_split(Y,2),np.array_split(W,2))])
 if wide:return info
 old=json.load(open(arch/'run/out/certification.json'))
 info['orthogonal']={}
 for scenario in ['joint','bootstrap_stress','margin125','margin150','margin200']:
  s=old[scenario];eta=1 if scenario in ['joint','bootstrap_stress'] else float(scenario[-3:])/100
  info[scenario]=max(0,1-(np.sqrt(1-s['F_cpeps'])+np.sqrt(lim[0]+eta*(lim[2]-lim[0])))**2)
  # B applied to the comparison vacuum has at least one high oscillator.
  # Its norm and the change of the low-mode ket add in quadrature.
  upper_loss=lim[0]+eta*(lim[2]-lim[0])
  sine=s['low']+s['high']-s['B']+np.hypot(s['B'],np.sqrt(upper_loss))+old['costs']['pole_sine']
  info['orthogonal'][scenario]=max(0,1-sine*sine)
 e=jack(groups(d['E']))/jack(W);e0=jack(groups(d['E0']))/jack(groups(d['W0']))
 info.update(E=e[0],E_se=se(e),ref_E=e0[0],difference=e[0]-e0[0],difference_se=se(e-e0),var=d['E2'].sum()/W.sum()-e[0]**2,ref_var=d['E02'].sum()/d['W0'].sum()-e0[0]**2)
 return info
def spectrum(b):
 S,H,M=np.moveaxis(jack(groups(b)),2,0)
 B=np.linalg.inv(np.linalg.cholesky(S));tr=lambda x:x.swapaxes(-1,-2)
 H=B@H@tr(B);E,U=np.linalg.eigh((H+tr(H))/2)
 g=E[:,4,0]-E[:,0,0]
 Y=3*(E-E[:,0,0,None,None])/g[:,None,None]
 var=np.diagonal(tr(U)@B@M@tr(B)@U,axis1=-1,axis2=-2)-E**2
 return Y,g,np.sqrt(np.maximum(var[0],0))
def towers(d,prefix=''):
 with open(arch/'run/out/towers38.csv') as f:labels=list(csv.DictReader(f))
 Y,g,sd=spectrum(d['gram']);P,_,_=spectrum(d['ref'])
 records=[];vectors=[];diffs=[];assigned=set()
 for row in labels:
  J,parity,r=int(row['J']),row['parity'],int(row['rank'])
  k=J*2+int(parity=='odd');j=r-int(k!=0)
  assert (k,j) not in assigned;assigned.add((k,j))
  a,b=Y[:,k,j],P[:,k,j]
  c=float(row['CFT']);x=a/c-1
  vectors.append(x);diffs.append(a-b)
  records.append(dict(J=J,parity=parity,rank=r,parent=row['parent'],depth=int(float(row['depth'])),CFT=c,dimension=a[0],sampling_se=se(a),error_pct=100*x[0],paired_reference=b[0],paired_reference_se=se(b),change=a[0]-b[0],change_se=se(a-b),residual_sd=sd[k,j],archived_dimension=float(row['d']),archived_se=float(row['se'])))
 assert len(assigned)==38
 recs=[]
 for k in range(14):
  for j in range(int(k==0),8):
   t=Y[:,k,j]
   recs.append(dict(J=k//2,parity=['even','odd'][k%2],rank=j+int(k!=0),dimension=t[0],sampling_se=se(t),matched=int((k,j) in assigned)))
 table(prefix+'all111.csv',recs);table(prefix+'ctns_R3_energy38.csv',records)
 a=np.array(vectors).T*100;b=np.array(diffs).T
 old=np.array([(r['paired_reference']/r['CFT']-1)*100 for r in records])
 rms=lambda x:np.sqrt(np.mean(x**2,axis=-1))
 ix=np.argmax(np.abs(a[0]))
 return dict(n=len(records),rms_pct=rms(a)[0],rms_se=se(rms(a)),max_pct=np.max(abs(a[0])),worst=records[ix],mean_abs_pct=np.mean(abs(a[0])),median_abs_pct=np.median(abs(a[0])),within_one=int(np.sum(abs(a[0])<1)),within_two=int(np.sum(abs(a[0])<2)),paired_rms=rms(old),shift_rms=rms(b)[0],shift_max=np.max(abs(b[0])),gap_T=g[0],gap_T_se=se(g),N_below6=sum(r['dimension']<6 for r in recs),max_matched=max(r['dimension'] for r in records),min_unmatched=min(r['dimension'] for r in recs if not r['matched']),below6_matched=sum(r['dimension']<6 for r in records))
def serializer(a):
 if isinstance(a,(np.ndarray,np.generic)):return a.tolist()
 raise TypeError
def report():
 d=get('spectra');assert np.array_equal(d['index'],np.arange(len(d['index'])))
 n=len(d['W'])//4*4
 d={k:a[:n] for k,a in d.items()}
 a=dict(test=measure_comb(d),spectrum=towers(d))
 if (out/(fn+'_wide.npz')).exists():a['wide']=measure_comb(get('wide'),True)
 if len(sys.argv)==1:assert n==192 and a['wide']['n']==6144
 s=json.dumps(a,default=serializer,indent=2);print(s);(out/'validation.json').write_text(s+'\n')
if __name__=='__main__':report()
