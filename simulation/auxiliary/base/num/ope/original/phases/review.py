"""Pure NumPy/SciPy replay. Pair choices within R and combine independent radii."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from scipy.optimize import brentq
from scipy.linalg import eigh
import json,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
res=here/'results'
Xstar=.20877513013376903
read=lambda p: json.loads(p.read_text())
def calc(M,dm=0,p=None):
 N,H=M[0,:p,:p],M[1,:p,:p]+.5*dm*M[4,:p,:p]
 return eigh((H+H.T)*.5,(N+N.T)*.5)
def meas(M,R,dm,p=None):
 e,v=calc(M,dm,p);c=v[:,0]
 y=c@M[:,:len(c),:len(c)]@c
 l=np.arange(5);a=1+l*(l+1)/(4*R)**2
 s=y[5:10]/((2*l+1)*np.sqrt(a))
 D=s[:-1]-s[1:]
 P=y[12:15].copy();P[0]-=y[11]**2
 C=P[0]-1.5*P[1]+.5*P[2]
 k=s/a**1.5
 q=np.arange(4);der=-np.diff(np.r_[0.,np.arange(1,5)*np.diff(k)])
 wick=1.5/(4*np.pi*R**2)*np.sum(der**2/(2*q+1))
 return np.array([e[0],D[1]/D[0],1-y[3]/(3*y[2]**2),(P[1]-P[2])/(P[0]-P[1]),C,C-wick,D[0],D[1],P[0]-P[1],P[1]-P[2],D[2]/D[1],D[3]/D[2],e[1]-e[0],y[2],y[4],*P,*s]),c/c[0]
names=['energy','X','U','Q','C','CminusWick','D0','D1','P01','P12','Z','W','source_gap','phi00_second','normal2','P0','P1','P2','S0','S1','S2','S3','S4']
def root(M,R,p=None):
 def G(dm):
  y,_=meas(M,R,dm,p)
  return y[7]-Xstar*y[6]
 s=max(.16,.35*(2/R)**1.5)
 if G(-s)*G(s)<0:
  mid=brentq(G,-s,s,xtol=2e-13)
 else:
  grid=np.linspace(-s,s,33);g=[G(t) for t in grid]
  br=[(a,b) for a,b,x,y in zip(grid,grid[1:],g,g[1:]) if x<0 and y>=0]
  if not br:raise ValueError(('root',min(g),max(g)))
  mid=brentq(G,*min(br,key=lambda ab:abs(sum(ab))))
 y,c=meas(M,R,mid,p)
 if min(y[6:8])<=0:raise ValueError('unphysical')
 return mid,y,c
def jk(x):
 n=len(x)-1
 return np.std(x[1:],axis=0)*np.sqrt(n-1)
def stats(x):
 n=len(x)-1;s=jk(x);q=student.ppf(.975,n-1)
 return {'value':x[0],'se':s,'lo':x[0]-q*s,'hi':x[0]+q*s,'bias':(n-1)*(x[1:].mean(0)-x[0])}
def joint(a,b,f):
 u=f(a[0],b[0]);n=len(a)-1;m=len(b)-1
 sa=jk(f(a,b[0]));sb=jk(f(a[0],b));s=np.hypot(sa,sb)
 df=(sa**2+sb**2)**2/(sa**4/(n-1)+sb**4/(m-1)+1.e-80);q=student.ppf(.975,df)
 return dict(value=u,se=s,lo=u-s*q,hi=u+s*q)
def repl(x,width):
 v=x.reshape(-1,width//64,*x.shape[1:]).mean(1)
 return np.concatenate([v.mean(0,keepdims=True),(v.sum(0)-v)/(len(v)-1)])
def quantities(m,fit):
 R=fit['R'];dm=fit['matched_dm'];h=fit['h']
 M=m['center']
 a,y,v=root(M,R)
 _,y5,_=root(M,R,5)
 a5=root(M,R,5)[0]
 q,z,_=root(m['centerq'],R)
 obj=dict(zip(names,y));obj.update(m=a+fit['m0'],gh_dU=z[2]-y[2],gh_dm=q-a,gh_dQ=z[3]-y[3],
   basis_dU=y[2]-y5[2],basis_dm=a-a5,basis_dQ=y[3]-y5[3],Q_to_Delta=3*y[3]/(1+y[3]))
 obj['X_at_training']=meas(M,R,dm)[0][1]
 def S(d,p='1',r='-1',k=h,ns=None):
  return (meas(m[p],R,d+k,ns)[0][1]-meas(m[r],R,d-k,ns)[0][1])/(2*k)
 obj['s']=S(a);obj['half']=S(a,'0.5','-0.5',h/2)
 obj['s_gh_diff']=S(q,'1q','-1q')-obj['s']
 obj['s_dev']=S(dm);obj['s_source']=S(a,'center','center',h/8)
 obj['s_p5']=S(a5,ns=5)
 for j in range(3):obj['tangent'+str(j)]=S(a,f's{j}_1',f's{j}_-1',h/2)
 for sign in (-1,1):
  b=sign*max(.16,.35*(2/R)**1.5)
  w=meas(M,R,b)[0]
  obj['signedG'+str(sign)]=(w[7]-Xstar*w[6])*sign
 for label,prefix in [('reference','at_reference'),('matched','at_match')]:
  def energy(t,key,tag=''):
   c=np.array(fit['candidates'][key][prefix]);V=m[t+tag]
   return c@(V[1]+(0. if label=='reference' else dm*.5)*V[4])@c/(c@V[0]@c)
  obj['dE_'+label]=energy('center','center')-energy('ref','base')
  obj['dE_first_'+label]=energy('t0','first')-energy('ref','base')
  obj['dE_last_'+label]=energy('center','center')-energy('t0','first')
  obj['raw_dE_'+label]=energy('rawcenter','center')-energy('rawref','base')
  obj['gh_dE_'+label]=energy('center','center','q')-energy('ref','base','q')-obj['dE_'+label]
 obj['gradient']=np.array([v@(m[f'g{i}'][1]+.5*a*m[f'g{i}'][2]-y[0]*m[f'g{i}'][0])@v/(v@M[0]@v) for i in range(8)])
 obj['E5_minus_E7']=meas(M,R,a,5)[0][0]-y[0]
 obj['dphi']=np.array([v@M[0]@v,np.linalg.eigvalsh(M[0])[0],np.linalg.cond(M[0])])
 obj['X_reference']=meas(M,R,0)[0][1]
 return obj
def getset(path):
 c=path.name[6:-4]
 with np.load(path) as zz:blocks=dict(zz)
 fit=read(res/f'path{c}.json')
 out={}
 for w in [64,128,256]:
  A={k:repl(v,w) for k,v in blocks.items()}
  reps=[quantities(m,fit) for m in [dict(zip(A,x)) for x in zip(*A.values())]]
  out[w]={k:np.stack([r[k] for r in reps]) for k in reps[0]}
 return c,out
def series(a,b):
 table={}
 for key in ['s','s_p5','half','s_source','s_dev','tangent0','tangent1','tangent2']:
  table['y_'+key]=joint(a[key],b[key],lambda x,y: np.log2(y/x))
 table['nu']=joint(a['s'],b['s'],lambda x,y:1/np.log2(y/x))
 table['dU']=joint(a['U'],b['U'],lambda x,y:y-x)
 table['DeltaE_thermal']=joint(a['s'],b['s'],lambda x,y:3-np.log2(y/x))
 for xx in ['D0','C','S0']:
  if min(a[xx].min(),b[xx].min())>0:
   table['Delta_'+xx]=joint(a[xx],b[xx],lambda x,y:1-.5*np.log2(y/x))
 table['eta']=joint(a['D0'],b['D0'],lambda x,y:1-np.log2(y/x))
 return table
def report(sets):
 data={}
 for w in [64,128,256]:
  t={key:v[w] for key,v in sets.items()}
  r={key:{k:stats(x) for k,x in v.items()} for key,v in t.items()}
  contrasts={}
  for R in [2,3,4,6]:
   for l in [4,6]:
    c,d=f'{R}_{R*l}',f'{R}_{R*(l+2)}'
    if c in t and d in t:
     contrasts[c+'to'+d]={k:stats(t[d][k]-t[c][k]) for k in ['s','U','m','Q','C','X_reference']}
  pairs={}
  for R in [2,3]:
   for l in [4,6,8]:
    c,d=f'{R}_{R*l}',f'{R*2}_{R*l*2}'
    if c in t and d in t:pairs[c+'to'+d]=series(t[c],t[d])
  data[w]=dict(results=r,paired=contrasts,exponents=pairs)
 return data
def main():
 with ProcessPoolExecutor(4) as ex:sets=dict(ex.map(getset,sorted(res.glob('blocks*.npz'))))
 d=report(sets)
 if '--check' in sys.argv:
  r=read(res/'summary.json')
  for w,v in d.items():
   for k,x in v['results'].items():
    for field,y in x.items():
     for stat,j in y.items():np.testing.assert_allclose(j,r[str(w)]['results'][k][field][stat],rtol=1.e-8,atol=1.e-10)
   for k,x in v['exponents'].items():
    for field,y in x.items():
     for stat,j in y.items():np.testing.assert_allclose(j,r[str(w)]['exponents'][k][field][stat],rtol=1.e-8,atol=1.e-10)
  print('verified all widths',len(sets),'sets')
 else:(res/'summary.json').write_text(json.dumps(d,indent=1,default=lambda x:x.tolist(),allow_nan=False))
 def fmt(v):return '%.5f+/-%.5f'%(v['value'],v['se'])
 for k,v in d[128]['results'].items():print(k,' '.join(f'{y} {fmt(v[y])}' for y in ['dE_reference','dE_matched','m','s','Q','C']), 'max |g/se|',round(max(abs(v['gradient']['value']/v['gradient']['se'])),1))
 for k,v in d[128]['exponents'].items():print(k,' '.join(f'{y} {fmt(v[y])}' for y in ['y_s','nu','Delta_D0','Delta_C'] if y in v))
if __name__=='__main__':main()
