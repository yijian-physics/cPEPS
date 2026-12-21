from ratios import *
os.chdir(root)
rows=[];seen=set()
for stage,n in [('tr',96),('pilot',128),('prod',512)]:
 for i in range(n):
  r=i%2;j=i//2
  with np.load(f'fields/{stage}_{i:04}.npz') as d:
   assert d['err']<1e-8 and np.isfinite(d['w']).all()
   w=d['w'];sha=str(d['sha'])
   sk=trseed(i) if stage=='tr' else key(r,int(stage=='prod'),j)
   np.testing.assert_array_equal(d['seed'],sk)
   assert sha not in seen
   seen.add(sha)
   rows.append(dict(stage=stage,index=i,stream='' if stage=='tr' else 'AB'[r],batch=i if stage=='tr' else j,seed=str(sk),sha=sha,sumw=w.sum(),sumw2=w@w,ew=(w@d['e'] if 'e' in d else ''),peak=w.max(),zeros=int((w==0).sum()),inverse_error=float(d['err']),cpu=float(d['cpu'])))
for r in range(2):
 d=np.load(f'maps/pilot{r}.npz')
 a=[np.load(f'fields/pilot_{i:04}.npz')['shell'] for i in range(r,128,2)]
 sw=sum(h['sumw'] for h in rows if h['stage']=='pilot' and h['stream']=='AB'[r])
 np.testing.assert_allclose(d['d'],np.maximum(1.,np.sum(a,axis=0)/sw)**.25,rtol=1e-14)
write('batches.csv',rows)
print(len(rows),'unique hashes and seeds verified')
# Retain all individual weights, in the same batch order as batches.csv.
weight_arrays={}
for stage,n in [('tr',96),('pilot',128),('prod',512)]:
 vals=[]
 for i in range(n):
  with np.load(root/'fields'/f'{stage}_{i:04}.npz') as dat: vals.append(dat['w'])
 w=weight_arrays[stage]=np.stack(vals)
 assert w.shape==(n,128)
 print(stage,w.shape,'ESS',w.sum()**2/(w*w).sum(),'zeros',(w==0).sum(),'peak',w.max()/w.sum())
np.savez_compressed(root/'results'/'weights.npz',**weight_arrays)
