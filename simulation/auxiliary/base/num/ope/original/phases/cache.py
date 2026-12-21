from core import *
from concurrent.futures import ProcessPoolExecutor
sets=[(2,8),(2,12),(2,16),(3,12),(3,18),(4,16),(4,24),(4,32),(6,24),(6,36)]
work=Path(os.environ.get("CTNS_CACHE","/tmp/ctns"))
def materialize(arg):
 R,L,stage=arg;name=f'{stage}{R}_{L}'
 base=work/name
 if (base/'ok').exists():return
 tic=time.process_time()
 z=raw(R,L,stage)
 c=Cache(R,L,z,batch=32 if L<=24 else 16)
 base.mkdir(exist_ok=True,parents=True)
 for k,v in c.arr.items():np.save(base/k,v)
 write(base/'ok',dict(seconds=time.process_time()-tic,n=c.n,meta=c.meta))
 print(name,c.n,time.process_time()-tic,flush=True)
def get(R,L,stage='a'):
 base=work/f'{stage}{R}_{L}'
 assert (base/'ok').exists(),base
 z=np.zeros((1,2,2,(L+1)**2))
 c=Cache(R,L,z,batch=1)
 for k in c.arr:c.arr[k]=np.load(base/f'{k}.npy',mmap_mode='r')
 c.n=len(c.arr['q'])
 return c
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:list(pool.map(materialize,[(R,L,sys.argv[1]) for R,L in sets if len(sys.argv)==2 or str(R) in sys.argv[2:]]))
