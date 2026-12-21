from common import *
import ast
from scipy import linalg as la
import evaluate as poly
# Read just the archived functions. Importing the original script at top level
# would trigger a full legacy campaign, including its hash assertions.
def archived(which,env):
 path=ROOT/'src/calibrate.py'
 tree=ast.parse(path.read_text())
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==which)
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
 return env[which]
def initpoly():
 with np.load(ROOT/'maps/modes.npz') as d:
  poly.sd=np.sqrt(.5/d['alpha'][:169]);poly.lap=d['A'][:169]/poly.sd**2
def select(k):
 t=time.time()
 path=ROOT/'maps'/f'Kfit{k}.npz'
 if path.exists():return
 p=poly.Plan(*map(int,k),21)
 assert p.mon[:,0].max()<169
 m=2*p.J+1
 log('sector',k,p.n,'started')
 S,H=np.zeros((2,p.n,p.n))
 for i in range(96):
  with np.load(ROOT/'training'/f'train{i}.npz') as z:
   f,r=poly.vals(p,z['x'],z['h'],z['e'])
   F=f.T*np.repeat(z['w']/m,m);S+=F@f;H+=F@r
   del F,f,r
 q=2+(k=='00')
 data={'cost':p.cost}
 def audit(tag,n,rank,vals):
  log(k,K,tag,n,rank,vals)
  data[f'info{K}']=np.r_[n,rank,vals.real,vals.imag]
 solve=archived('solve',dict(la=la,np=np,log=audit))
 for K in KLIST:
  n=int((p.cost<=K).sum())
  assert np.all(p.cost[:n]<=K) and np.all(p.cost[n:]>K)
  U=solve(S[:n,:n],H[:n,:n],q)
  assert U.shape==(n,q) and np.isfinite(U).all()
  np.testing.assert_allclose(U.T@S[:n,:n]@U,(U.T@S[:n,:n]@U).T,atol=1e-7,rtol=1.e-7)
  data[f'U{K}']=U
 save(path,**data)
 log('sector',k,'finished',time.time()-t)
if __name__=='__main__':
 t=time.time();initpoly()
 with mp.get_context('fork').Pool(4) as pool:pool.map(select,KEYS[::-1])
 dat('logs/selection_time.json',dict(start=t,end=time.time(),workers=4))
