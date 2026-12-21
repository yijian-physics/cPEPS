"""Standalone matrix replay for the small-sphere analysis. NumPy and SciPy only."""
from pathlib import Path
import sys,hashlib
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'phases'))
from review import *
def chk(manifest,root=base):
 for p,h in read(manifest).items():assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
def fixed(M,c,r,dm=0):
 v=np.array(c);q=v@M@v;q=q/q[0]
 n=np.arange(5);a=1+n*(n+1)/(4*r)**2;s=q[5:10]/((2*n+1)*np.sqrt(a));d=-np.diff(s)
 P=q[12:15].copy();P[0]-=q[11]**2
 return dict(E=q[1]+.5*dm*q[4],X=d[1]/d[0],U=1-q[3]/(3*q[2]**2),Q=(P[1]-P[2])/(P[0]-P[1]),D0=d[0],C=P[0]-1.5*P[1]+.5*P[2],norm=q[4],S0=s[0],S1=s[1],S2=s[2])
def torep(z,single,w):
 a={k:repl(v,w) for k,v in z.items()}
 rr=[single(dict(zip(a,v))) for v in zip(*a.values())]
 return {k:np.array([r[k] for r in rr]) for k in rr[0]}
def matrix(file):
 k=file.stem;s=read(base/f'fit/f{k}.json');r=s['R'];h=s['h'];t=s['states']
 if (base/f'fit/pred{k}.json').is_file():t.update({'test'+j:jv for j,jv in read(base/f'fit/pred{k}.json').items()})
 def fn(z):
  def get(tag,p=None,dm=None):
   if dm is None:dm=t[tag]['dm'] if tag in t else 0.
   return meas(z[tag],r,dm,p)[0]
  def F(tag):return fixed(z[tag],t[tag]['src'],r,t[tag]['dm'])
  y=get('m4');g=F('m4');a=dict(zip(names,y))
  for lab in ['warm','base','m3','m5']:
   f=F(lab)
   for name in ['E','X','Q','U','D0']:a['vs_'+lab+'_'+name]=g[name]-f[name]
  a.update(E_frozen=g['E'],X_frozen=g['X'],s=(get('d1')[1]-get('d-1')[1])/(2*h),HF=(get('d1')[0]-get('d-1')[0])/(2*h)-y[14]/2)
  for lab,u in [('p5',get('m4',5)),('p9',get('nine')),('gh',get('gh'))]:
   for i,n in enumerate(['E','X','U','Q']):a[lab+'_'+n]=u[i]-y[i]
  b=get('matched')
  a.update(match_s=(get('p1')[1]-get('p-1')[1])/(2*h),match_X=b[1],match_Q=b[3],match_D0=b[6],match_U=b[2])
  if 'test0' in t:
   u=get('test0')
   a.update(new_s=(get('test1')[1]-get('test-1')[1])/(2*h),new_X=u[1],new_U=u[2],new_Q=u[3],new_D0=u[6],new_X_frozen=F('test0')['X'],dXlaw=u[1]-y[1])
  return a
 with np.load(file) as z:arr=dict(z)
 return k,{w:torep(arr,fn,w) for w in (64,128,256)}
def pairs(sets):
 out={}
 for w in [64,128,256]:
  t={k:v[w] for k,v in sets.items()}
  r={key:{k:stats(x) for k,x in v.items()} for key,v in t.items()}
  contrast={};exps={}
  for i,a in t.items():
   m,l=map(int,i.split('_'))
   for j,b in t.items():
    n,ll=map(int,j.split('_'))
    if m==n and ll>l and len(a['X'])==len(b['X']):
     contrast[i+'_'+j]={k:stats(b[k]-a[k]) for k in ['energy','s','U','X','Q','C','D0','E_frozen','X_frozen']}
    if n==2*m and ll==2*l:
     e={}
     for label in ('','new_','match_'):
      if label+'s' not in b or label+'s' not in a:continue
      e[label+'nu']=joint(a[label+'s'],b[label+'s'],lambda x,y:1./np.log2(y/x))
      e[label+'eta']=joint(a[label+'D0'],b[label+'D0'],lambda x,y:1-np.log2(y/x))
      e[label+'Udiff']=joint(a[label+'U'],b[label+'U'],lambda x,y:y-x)
     exps[i+'_'+j]=e
  out[str(w)]=dict(results=r,paired=contrast,exponents=exps)
 return out
def save(f,t):
 if '--check' not in sys.argv:f.write_text(json.dumps(t,indent=1,allow_nan=False,default=lambda a:a.tolist()))
 else:
  def test(x,y):
   if isinstance(x,dict):
    assert set(x)==set(y)
    for k in x:test(x[k],y[k])
   else:np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-9)
  test(t,read(f));print('verified',f.name)
def fmt(z):return f"{z['value']:.5f}±{z['se']:.5f}"
if __name__=='__main__':
 chk(base/'FROZEN.json')
 z=sorted((base/'readout').glob('*.npz'))
 assert len(z)==19
 with ProcessPoolExecutor(3) as ex:sets=dict(ex.map(matrix,z))
 res=pairs(sets);save(base/'summary.json',res)
 for k,y in res['128']['results'].items():print(k,' '.join(f'{j} {fmt(y[j])}' for j in ['energy','X','U','s','Q','new_X','new_s','new_Q'] if j in y))
 for k,y in res['128']['exponents'].items():print(k,' '.join(f'{j} {fmt(v)}' for j,v in y.items() if 'diff' not in j))
