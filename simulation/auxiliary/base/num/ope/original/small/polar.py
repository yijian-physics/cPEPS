"""One-parameter auxiliary pole search, all 8 interactions reoptimized at fixed physical masses."""
from polar_draw import *
from predict import *
from shape import displaced
from evaluate import rh
pdir=base/'polar'
def cohort(r,l,stage):
 tag=stage+str(int(r*10));folder=tmp/tag
 while not (base/'runs'/tag/'receipt.json').exists():time.sleep(2)
 rawpath=folder/f'samples_L{l}.npy'
 with rawpath.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==load(base/'runs'/tag/'receipt.json')['files'][str(l)]['sha256']
 z=np.load(rawpath,mmap_mode='r').reshape(-1,2,2,(l+1)**2)
 c=Cache(r,l,z,batch=24)
 return c,z
def shifted(c,z,d,orders=(192,)):
 if d==0:return c
 return displaced(c,z,np.array([0,0,d,-d,0]),{(o,7):c.quad(o,7)[-1] for o in orders})
def solve(c,B,origin,start,D,reg,dm=0):
 e0=fast(c,B,start,dm,192,grad=False)[0]
 def cost(u):
  t=start+D@u
  try:
   if max(abs(t-origin))>.85:raise ValueError
   e,g,v,_=fast(c,B,t,dm,192)
   if not np.isfinite(e) or e<e0-.4:raise ValueError
   diff=t-origin
   return e+.5*(reg*diff)@diff,D.T@(g+reg*diff)
  except (ValueError,np.linalg.LinAlgError):return e0+2,np.zeros_like(u)
 ans=minimize(cost,np.zeros(8),jac=True,method='BFGS',options=dict(gtol=2.e-6,maxiter=28))
 t=start+D@ans.x
 y=record(c,B,t,dm)
 e,g,src,_=fast(c,B,t,dm,192)
 assert abs(e-y['y'][0])<1e-9
 y['opt']=dict(grad=max(abs(ans.jac)),rawgrad=g,n=ans.nfev,cost=ans.fun,move=max(abs(t-origin)))
 y['valid']=bool(max(abs(ans.jac))<.0001 and y['ess'][0]>.55 and y['ess'][1]>.2 and y['opt']['move']<.83)
 return y
def prepare(r,l):
 c,z=cohort(r,l,'p')
 sourcefile=file(r, min(l,15) if r==1.5 else l)
 f=load(sourcefile);anchor=np.array(f['states']['m4']['t'])
 B=train(c,anchor);k=key(r,l)
 np.save(pdir/f'B{k}.npy',B)
 reg=regular(c)*.65
 w,S,u=makeH(c,B,anchor)
 T=u['H']+np.diag(reg)
 reg*=max(1.,-2*min(w)/.65)
 D=np.linalg.inv(np.linalg.cholesky(u['H']+np.diag(reg))).T
 return c,z,B,anchor,D,reg
grid=[0.,.18,.32,.46,.60]
def scan(pair):
 r,l=pair;k=key(r,l)
 c,z,B,a,D,reg=prepare(r,l)
 res=dict(r=r,l=l,origin=a,reg=reg,scale=D,grid=grid,states={})
 for i,d in enumerate(grid):
  try:
   q=shifted(c,z,d)
   x=solve(q,B,a,a,D,reg)
   res['states'][str(i)]=x
   print(k,d,'E,X,U,Q',x['y'][:4].round(6),'ess,grad,move',x['ess'][0],x['opt']['grad'],x['opt']['move'],x['valid'],flush=True)
   del q
  except (ValueError,np.linalg.LinAlgError) as err:print(k,d,'error',err,flush=True)
  write(pdir/f'a{k}.json',res)
 sel=min([j for j,v in res['states'].items() if v['valid']],key=lambda j:res['states'][j]['opt']['cost'])
 res['selected']=sel
 res['h']=.012*(2/r)**1.6
 for j in sorted(set(['0',sel])):
  q=shifted(c,z,grid[int(j)])
  t=np.array(res['states'][j]['t'])
  res['states'][j]['offsets']={str(s):solve(q,B,a,t,D,reg,s*res['h']) for s in (1,-1)}
  del q
 write(pdir/f'a{k}.json',res)
 print(k,'selected',sel,flush=True)
def allpairs():return [(r,l) for r,ls in focus.values() for l in ls]
if __name__=='__main__':
 pairs=allpairs()
 if len(sys.argv)>1:pairs=[(r,l) for r,l in pairs if key(r,l) in sys.argv[1:]]
 with ProcessPoolExecutor(4) as ex:list(ex.map(scan,pairs))
