"""Collect the complete set of 512-field blocks and fitted maps for one size."""
import sys, shutil
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
def collect(tag,destination,partial=False):
    r=here/tag
    out=Path(destination)/('t'+tag[1:]+'0')
    out.mkdir(exist_ok=True,parents=True)
    matrices={}
    keys=['00','01']
    if tag=='T20' and not partial:keys+=['100','101','110','111','200','201','210','211','221']
    for k in keys:
        blocks=[];sam=[]
        for j in range(128):
            with np.load(r/'samples'/f'S{k}_{j:03}.npz') as v:
                blocks.append(v['G']);sam.append(v['sample'])
        matrices[k]=np.stack(blocks)
        assert matrices[k].shape==(128,3,8,8)
        if 'sample' in matrices:np.testing.assert_array_equal(matrices['sample'],sam)
        else:matrices['sample']=np.array(sam)
    assert np.isfinite(np.stack([matrices[k] for k in keys])).all()
    np.savez_compressed(out/'blocks.npz',**matrices)
    for f in ['model','pilot0','pilot1']+['S'+k for k in keys]:
        shutil.copyfile(r/'maps'/(f+'.npz'),out/(f+'.npz'))
    shutil.copyfile(r/'mf/output'/out.name/'new.npz',out/'new.npz')
    shutil.copyfile(r/'results/batches.csv',out/'batches.csv')
    print(out,keys)
if __name__=='__main__':collect(sys.argv[1],sys.argv[2],'--zero' in sys.argv)
