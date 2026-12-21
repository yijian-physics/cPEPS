from polar import *
from summary import chk
from engine_core import physical
from copy import copy
cal=base/'cal'
ht=base/'reference/calibration'
spheres=[(1.,12),(1.25,15),(1.5,18)]
def code(r):return str(round(r*100))
def getdata(r,l,stage):
 if r!=1.25:return cohort(r,l,stage)
 name=stage+'125';f=tmp/name/f'samples_L{l}.npy'
 with f.open('rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==load(base/'runs'/name/'receipt.json')['files'][str(l)]['sha256']
 z=np.load(f,mmap_mode='r').reshape(-1,2,2,(l+1)**2)
 return Cache(r,l,z,batch=24),z
def prep(r,l):
 if r!=1.25:return prepare(r,l)
 c,z=getdata(r,l,'p')
 ss=[load(pdir/f'a{k}.json') for k in ('10_12','15_18')]
 a=np.mean([s['origin'] for s in ss],0)
 B=train(c,a)
 w,S,u=makeH(c,B,a)
 reg=regular(c)*.65*max(1.,-2*min(w)/.65)
 D=np.linalg.inv(np.linalg.cholesky(u['H']+np.diag(reg))).T
 return c,z,B,a,D,reg
def find(pair):
 r,l=pair;c,z,B,a,D,reg=prep(r,l)
 q=shifted(c,z,.18)
 hist=[];d=0.;t=a
 for i in range(8):
  y=solve(q,B,a,t,D,reg,d)
  t=y['t'];err=y['y'][1]-Xstar
  hist.append(y)
  if abs(err)<2.e-6:break
  if i==0:s=r**1.58*.196
  else:s=(err-old)/(d-prev)
  assert s>0
  old=err;prev=d
  d-=err/s
 assert abs(err)<2.e-6 and y['valid'],(r,err,y['opt'])
 return dict(m=c.m0+d,hist=hist)
def own():
 with ProcessPoolExecutor(2) as ex:x,y=ex.map(find,[spheres[0],spheres[-1]])
 xi=(x['m']-y['m'])/(1-1/1.5**2)
 p=dict(mbar=x['m']-xi,xi=xi,endpoint1=x,endpoint15=y,prediction=x['m']+xi*(1/1.25**2-1))
 print('cPEPS law',p['mbar'],xi,p['prediction'],flush=True)
 write(cal/'law.json',p)
def specs(r):
 def getm(o):return o['mbar']+o['xi']/r**2
 fits=load(ht/'predictions.json')['fits']
 out={'original':(68,.39721969484937203+.13230115696998754/r**2),'ctns':(68,getm(load(cal/'law.json')))}
 for g in (68,56,80):out['ht'+str(g)]=(g,getm(fits[f'g{g}_full']))
 return out
def convert(q,b,g,m):
 # H_new = H_ref + dr V2/2 + dg V4/24. Also transform the regression matrices.
 u=copy(q);u.arr=dict(q.arr)
 dg=g-68;dr=physical(q.R,g,m,0.).r-q.K.m.p.r
 u.g=g;u.d=q.d+dr;u.m0=m
 A=q.arr['etc'].copy();A[:,0]+=.5*dr*A[:,1]+dg/24*A[:,2];u.arr['etc']=A
 B=b.copy();B[:,1]+=.5*dr*b[:,4]+dg/24*b[:,10]
 return u,B,dr,dg
def fit_small(pair):
 r,l=pair;c,z,B,a,D,reg=prep(r,l)
 np.save(cal/f'b{code(r)}.npy',B)
 out=dict(r=r,l=l,origin=a,D=D,reg=reg,states={})
 for delta in (.18,0.):
  q=shifted(c,z,delta)
  for name,(g,m) in specs(r).items():
   if delta==0 and name not in ('ht68','original'):continue
   u,b,dr,dg=convert(q,B,g,m)
   y=solve(u,b,a,a,D,reg,0)
   label=name if delta else 'zero_'+name
   y.update(dr=dr,dg=dg,g=g,m=m,delta=delta)
   if name in ('ctns','ht68') and delta:
    y['stencil']={str(j):solve(u,b,a,y['t'],D,reg,.01*j) for j in (-1,1)}
   ref=chunks(q,B,y['t']).mean(0)
   ref[1]+=.5*dr*ref[4]+dg/24*ref[10]
   assert np.max(abs(meas(ref,r,0)[0]-y['y']))<1.e-8
   out['states'][label]=y
   print(r,label,g,m,y['y'][:4],y['opt']['grad'],y['valid'],flush=True)
  del q
 write(cal/f'p{code(r)}.json',out)
def seal():
 paths=[*cal.glob('p*.json'),*cal.glob('b*.npy'),cal/'law.json',cal/'plan.md',base/'cross.py',ht/'predictions.json']
 assert len(paths)==10
 write(cal/'seal.json',{str(f.relative_to(base)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
def check(pair):
 chk(cal/'seal.json')
 r,l=pair;c,z=getdata(r,l,'h');b=np.load(cal/f'b{code(r)}.npy')
 data={};meta={}
 for delta in (.18,0.):
  q=shifted(c,z,delta,(192,256))
  for name,st in load(cal/f'p{code(r)}.json')['states'].items():
   if st['delta']!=delta:continue
   for tag,x in [('',st)]+list(st.get('stencil',{}).items()):
    t=np.array(x['t']);v=np.array(x['src'])
    np.testing.assert_allclose(q.params(t)[1],x['theta'],atol=1e-10)
    M=chunks(q,b,t)
    M[:,1]+=.5*(st['dr']+x['dm'])*M[:,4]+st['dg']/24*M[:,10]
    data[name+tag]=M
    meta[name+tag]=dict(ess=support(q,t,v,192),cond=np.linalg.cond(M.mean(0)[0]))
    if not tag:
     U=chunks(q,b,t,o=256)
     U[:,1]+=.5*st['dr']*U[:,4]+st['dg']/24*U[:,10]
     meta[name]['gh']=np.max(abs(meas(M.mean(0),r,0)[0]-meas(U.mean(0),r,0)[0]))
  del q
 np.savez_compressed(cal/f'rows{code(r)}.npz',**data)
 write(cal/f'checks{code(r)}.json',meta)
 print(r,'validated',flush=True)
if __name__=='__main__':
 if 'hold' not in sys.argv:
  own()
  while not (ht/'predictions.json').exists():time.sleep(3)
  with ProcessPoolExecutor(3) as ex:list(ex.map(fit_small,spheres))
  seal()
 with ProcessPoolExecutor(3) as ex:list(ex.map(check,spheres))
