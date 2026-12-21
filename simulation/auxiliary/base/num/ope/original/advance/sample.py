import sys,os,hashlib,time,shutil
from pathlib import Path
basepath=Path(__file__).resolve().parent
sys.path.insert(0,str(basepath.parent/'small'))
from repeat_fit import orig, sg, state, set_theta, load, write, specs, np, ProcessPoolExecutor
work=Path(os.getenv('ADV_CACHE',str(basepath.parent/'cache_advance')))
meta=basepath/'draw'
def ref(i):
 if i<=175:return orig(i)
 k={200:'20_24',250:'25_20',300:'30_24'}[i]
 return load(basepath.parent/f'small/polar/a{k}.json')['states']['1']
def law(i):return specs(i/100)['ctns'][1]
def levels(i):
 return {100:[8,12,16],125:[10,15,20],150:[12,18,24],175:[14,21,28],200:[16,24,32],250:[20,30],300:[24,36]}[i]
def build(i,l):
 return set_theta(state(i/100,l),ref(i)['theta'])
def draw(tag):
 i=int(tag[1:]);g=tag[0]
 states=[build(i,l) for l in levels(i)]
 seed={'a':13672000,'b':23672000,'h':33672000,'q':43672000}[g]+i
 n={'a':2048,'b':2048,'h':4096,'q':4096}[g]
 if i>=250 and g=='a':n=1536
 if i>=250 and g=='h':n=3072
 dest=meta/tag;dest.mkdir(parents=True,exist_ok=True)
 sg.generate(states,work/tag,seed,n,384)
 for f in ('MANIFEST.json','progress.json','receipt.json'):shutil.copyfile(work/tag/f,dest/f)
 print('COMPLETE',tag,flush=True)
def readz(tag,l):
 f=work/tag/f'samples_L{l}.npy'
 while not (meta/tag/'receipt.json').exists():time.sleep(2)
 with f.open('rb') as a:assert hashlib.file_digest(a,'sha256').hexdigest()==load(meta/tag/'receipt.json')['files'][str(l)]['sha256']
 return np.load(f,mmap_mode='r').reshape(-1,2,2,(l+1)**2)
if __name__=='__main__':
 with ProcessPoolExecutor(int(os.getenv('WORKERS',6))) as p:list(p.map(draw,sys.argv[1:]))
