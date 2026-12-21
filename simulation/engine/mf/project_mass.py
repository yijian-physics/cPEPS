"""The exact submatrices used in the calibration, resolved by field."""
from pathlib import Path
import numpy as np,sys,time
import spectrum67 as s
def project(x,h,e,V,w):
 out={}
 if s.geo=='s':
  for k,Y,T in s.sp.vals(x,h,e):
   if k not in ('00','01','10','11','20'):continue
   b=s.B[k][:,:2+int(k=='00')]
   f=Y@b;op=T@b
   def mat(a,b):return np.einsum('bmi,bmj->bij',a,b)*w[:,None,None]/Y.shape[1]
   A=mat(f,f)
   out[k]=np.stack([A,mat(f,op),A*V[:,None,None]],axis=1)
 else:
  for k in ['00','01']:
   P,D=s.lv.values(x,h,s.terms[k])
   b=s.B[k][:,:1+int(k=='00')]
   u=b.T@P;v=b.T@D+u*e
   def mat(a,b):return np.einsum('ib,jb->bij',a.conj(),b).real*w[:,None,None]
   A=mat(u,u)
   out[k]=np.stack([A,mat(u,v),A*V[:,None,None]],axis=1)
 return out
def run(tag):
 path=Path('records')/(tag+'.npz')
 if path.exists():return
 data=[dict(np.load('runs/'+tag+'_'+str(j)+'.npz')) for j in range(4)]
 t=time.process_time();s.params(tag);s.B=dict(np.load(s.of/'maps.npz'))
 if s.geo=='s':s.sp.groups=s.sp.groups[:1]
 setup=time.process_time()-t
 out=dict(times=np.stack([d['times'] for d in data]),setup=setup,tests=data[0]['tests'])
 for k in ('acc','dh','mon'):out[k]=np.hstack([d[k] for d in data])
 for prefix in ['h','i']:
  t=time.process_time()
  vals=[]
  for d in data:
   for i in range(0,len(d['hw']),256):
    vals.append(project(*(d[prefix+k][i:i+256] for k in 'xheVw')))
  mats={k:np.concatenate([v[k] for v in vals]) for k in vals[0]}
  out[prefix+'proj']=time.process_time()-t
  for k in ['e','w','V']:mats[k]=np.concatenate([d[prefix+k] for d in data])
  mats['x0']=np.concatenate([d[prefix+'x'][:,0] for d in data])
  for k,y in mats.items():
   # time, chain. HIS columns interleave all proposal batches, including both widths.
   if prefix=='h':out[prefix+k]=np.concatenate(np.split(y.reshape(256,16,*y.shape[1:]),4),axis=1)
   else:out[prefix+k]=y.reshape(64,64,*y.shape[1:])
 np.testing.assert_array_equal(out['hx0'],out['mon'][-64:])
 print(tag,'proj',out['hproj'],out['iproj'],'sample',out['times'].sum(0))
 np.savez_compressed(path,**out)
if __name__=='__main__':
 Path('records').mkdir(exist_ok=True)
 for tag in sys.argv[1:]:run(tag)
