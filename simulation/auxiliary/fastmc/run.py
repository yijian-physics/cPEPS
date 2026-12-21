from config import *
import ctypes as ct
so=ct.CDLL(str(Path(__file__).with_name('kernel.so')))
ptr=ct.c_void_p
so.init_map.argtypes=[ct.c_int,ct.c_int,ptr]
so.init_map.restype=ptr
so.run_map.argtypes=[ptr]*8
so.run_map.restype=None
so.free_map.argtypes=[ptr]
so.free_map.restype=None
widths=[8,12,16,20,24,32,40,48,50,54,60,64,72,80,90,96,100,108,120,128,144,150,160,192,200,216,240,256]
class Action:
 def __init__(self,orig,L,width=None):
  self.orig=orig
  width=width or min(w for w in widths if w>4*L)
  if not 0<L<64 or width<=4*L or width>256:raise ValueError("unsupported spherical grid")
  b=np.ascontiguousarray(orig.maps.b,dtype=np.float64)
  if b.shape!=(2*L+1,L+1,2*L+1):raise ValueError('wrong latitude transform')
  self.obj=so.init_map(L,width,b.ctypes.data)
  self.const=[np.ascontiguousarray(v,dtype=np.float64) for v in [orig.plus,orig.minus,orig.poly,orig.weights[::4*L+1]*((4*L+1)/width)]]
  if [v.shape for v in self.const]!=[((L+1)**2,2,2)]*2+[(8,),(2*L+1,)]:raise ValueError("wrong action coefficients")
  self.ptrs=tuple(a.ctypes.data for a in self.const)
  self.shape=(4,2,2,(L+1)**2)
 def __call__(self,z,theta):
  if z.shape!=self.shape or not z.flags.c_contiguous or z.dtype!=np.float64:raise ValueError('require four contiguous double-precision chains')
  if not np.array_equal(theta,self.orig.theta):raise ValueError('compiled for a fixed tensor')
  res=np.empty(4);grad=np.empty_like(z)
  so.run_map(self.obj,z.ctypes.data,*self.ptrs,res.ctypes.data,grad.ctypes.data)
  return res,grad
 def __del__(self):
  if hasattr(self,'obj'):so.free_map(self.obj)
def prepare(i):
 st=par(i)['st'];K=f.core.kernel(st);m=K.m;t=m.frozen_theta.copy()
 a=f.sg.BinaryAction(m,t)
 z=np.random.default_rng(951).normal(size=(4,2,2,m.n))
 v,d=a(z,t);aa,b=m.action_and_grad_z(z,t)
 np.testing.assert_allclose(v,aa,atol=2.e-10,rtol=1e-11)
 np.testing.assert_allclose(d,b,atol=2.e-10,rtol=1e-11)
 return K,m,t,a,z,v,d
def bench(i):
 K,m,t,a,z,v,d=prepare(i)
 for width in [None]+[w for w in widths if 4*m.L<w<=5.6*m.L]:
  b=Action(a,m.L,width) if width else a
  e,g=b(z,t)
  report('check',width,np.max(abs(e-v)),np.max(abs(g-d)))
  np.testing.assert_allclose(v,e,atol=2.e-10,rtol=1e-11);np.testing.assert_allclose(d,g,atol=2.e-10,rtol=1e-11)
  t0=time.process_time()
  for j in range(100):b(z,t)
  report('bench',i,width,10*(time.process_time()-t0),'ms')
if __name__=='__main__' and sys.argv[1]=='bench':bench(int(sys.argv[2]))
class Short(f.sg.PersistentHMC):
 def trajectory(self,steps=None):
  return super().trajectory(steps if steps is not None else int(self.schedule_rng.integers(2,5)))
def draw(i,j,n=4096):
 compact=os.environ.get("FASTMC_COMPACT","0")=="1"
 assert j>=20 and j<100
 seed=267410000+i*100+j
 name=f'z{i}_{j}'
 target=tmp/(name+('.compact.npy' if compact else '.npy'))
 if target.exists() and (out/f'{name}.json').exists():return
 report('building',i,j)
 K,m,t,a,z,v,d=prepare(i)
 fast=Action(a,m.L)
 e,g=fast(z,t)
 np.testing.assert_allclose(v,e,atol=2.e-10,rtol=1e-11);np.testing.assert_allclose(d,g,atol=2.e-10,rtol=1e-11)
 err=[float(np.max(abs(v-e))),float(np.max(abs(g-d)))]
 m.action_and_grad_z=fast
 del K, m.Y  # No dense matrix needed after the oracle test.
 if globals().get("__token") is not None:__token.close()
 sim=Short(m,t,chains=4,seed=seed,trajectory_steps=3)
 report('start',i,j,n,err)
 def progress(s):
  if s['draws']%512==0 or s['draws']==128:report('sample',i,j,s)
 rec=sim.sample(draws=n,burn=384,adapt=192,progress=progress)
 rec["diagnostics"]["trajectory_steps_range"]=[2,4]
 rec["diagnostics"]["compiled_force_max_abs_errors"]=err
 rec["diagnostics"]["nlon"]=min(w for w in widths if w>4*m.L)
 p=tmp/f'{name}.pending'
 extra={}
 if compact:
  # Preserve the digest of the canonical double-precision .npy without a large extra file.
  import io
  q=rec['z']
  header=io.BytesIO();np.lib.format.write_array_header_1_0(header,np.lib.format.header_data_from_array_1_0(q))
  digest=hashlib.sha256(header.getvalue());digest.update(memoryview(q).cast('B'));sha=digest.hexdigest()
  h=np.lib.format.open_memmap(p,mode="w+",shape=q.shape,dtype=np.float32)
  for lo in range(0,len(q),128):h[lo:lo+128]=q[lo:lo+128]
  h.flush();del h
  with p.open('rb') as h:extra['compact_sha256']=hashlib.file_digest(h,'sha256').hexdigest()
 else:
  with p.open('wb') as h:np.save(h,rec['z'])
  with p.open('rb') as h:sha=hashlib.file_digest(h,'sha256').hexdigest()
 save(out/f'{name}.json',dict(i=i,L=int(.12*i),j=j,n=n,seed=seed,sha256=sha,info=rec['diagnostics'],**extra))
 p.replace(target)
 report('done',i,j,rec['diagnostics']['acceptance_by_chain'],rec['diagnostics']['action_diagnostic'])
if __name__=='__main__' and sys.argv[1]!='bench':
 if int(sys.argv[1])>=325:
  import memguard
  __token=memguard.wait(int(sys.argv[1]))
 draw(*map(int,sys.argv[1:]))
