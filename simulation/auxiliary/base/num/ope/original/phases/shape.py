"""Measure the outstanding log-width, log-rho, two pole and log-beta gradients."""
from fit import *
from copy import deepcopy
idx=np.array([0,1,11,12,13])
def displaced(c,raw,y,orig):
 st=deepcopy(c.st);v=np.array(st['theta']);v[idx]+=y;st['theta']=v.tolist()
 # The standard transverse normal is identified in each geometry's own frame.
 # Rotate the single integrated harmonic, leaving all other normals fixed.
 tmp=Cache(c.R,c.L,raw[:1],st=st,batch=1)
 z=np.array(raw,copy=True)
 a=c.K.ev.axis;d=tmp.K.ev.axis
 u=z[:,0,:,0]@a;w=z[:,0,:,0]@np.array([-a[1],a[0]])
 z[:,0,:,0]=u[:,None]*d+w[:,None]*np.array([-d[1],d[0]])
 q=Cache(c.R,c.L,z,st=st,batch=24)
 for o,p in orig:
  q.quads[o,p]=q.quad(o,p)[:-1]+(orig[o,p],)
 return q
def sample(c,t,B,dm,n0=768):
 step=.006
 sl=(np.linspace(0,len(raw(c.R,c.L,'a'))//4-1,n0//4).astype(int)[:,None]*4+np.arange(4)).ravel()
 z=raw(c.R,c.L,'a')[sl];A={(144,7):c.quad(144,7)[-1][sl]}
 M=chunks(c,B,t,o=144).mean(0)
 d=np.eye(5)*step
 def evaluate(dx):
  q=displaced(c,z,dx,A)
  return chunks(q,B,t,o=144,b=16)
 Z=evaluate(np.zeros(5))
 out=[]
 for v in d:
  a=evaluate(v);b=evaluate(-v)
  pair=np.stack([a-Z,b-Z]);n=len(a)
  def info(Y):
   MM=M+Y
   e,u=calc(MM,dm)
   y,_=meas(MM,c.R,dm)
   return np.array([e[0],y[1],y[2],y[3]])
  def derivatives(q):
   va,vb=[info(i) for i in q]
   return np.array([(va-vb)/(2*step),(va+vb-2*info(0))/step**2])
  avg=pair.mean(1)
  gr=derivatives(avg)
  reps=np.stack([derivatives((avg*n-a)/(n-1)) for a in pair.transpose(1,0,2,3,4)])
  out.append(dict(value=gr,se=reps.std(axis=0)*np.sqrt(n-1)))
 return dict(grad=np.stack([q['value'][0] for q in out]),error=np.stack([q['se'][0] for q in out]),diag=np.stack([q['value'][1] for q in out]),n=len(z),step=step)
def inspect(arg):
 R,L=arg
 t,_=init8(R,L);c=development(R,L);B=train(c,initial(c));dm=prof(c,B,t)[1]
 r=sample(c,t,B,dm,1024 if R<=4 else 768)
 write(here/f'results/geometry{R}_{L}.json',r)
 print(R,L,'grad',r['grad'][:,0].round(5),'err',r['error'][:,0].round(5),'diag',r['diag'][:,0].round(4),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as ex:list(ex.map(inspect,[(r,l) for r,l in sets if str(r) in sys.argv[1:]]))
