"""Run the manuscript estimators at the mass and vacuum used in the spectrum."""
from params import *
import importlib.util
import calculate as a, evaluate67 as ev, quality as tq
def trace_batch(rep):
    import core
    spec=importlib.util.spec_from_file_location('tor_trace',root/'mf/torus/trace.py')
    trace=importlib.util.module_from_spec(spec);spec.loader.exec_module(trace)
    def model_at_input(i,W=None):
        m=core.Model(i,W)
        m.mass=M;m.r=M+58*m.dr
        return m
    trace.Model=model_at_input
    assert model_at_input(200,13).r==np.load(root/'maps/model.npz')['r']
    log('Torus trace',rep,M)
    trace.run(200,2000+rep,160,160,264,40,'v2loop')
def residuals(mode,nworkers):
    os.chdir(root/'mf')
    ev.setup(TAG)
    ev.m.mass=M;ev.m.r=M+58*ev.m.dr
    assert a.m is ev.m and ev.m.r==np.load(root/'maps/model.npz')['r']
    assert np.array_equal(ev.b,np.load('output/t200/new.npz')['b'])
    log('Torus fidelity',mode,'m r',M,ev.m.r)
    ev.run(ev.test if mode=='resid' else ev.center,0,128,nworkers)
def collect():
    d=root/'mf/output/t200'
    paths=[root/'mf/torus/out'/f'v2loop200_{2000+i}.npz' for i in range(4)]
    z=np.concatenate([np.load(f)['data'][:,0] for f in paths])*np.exp(2.64*(.835-.825))
    w=np.stack([np.load(d/f'v{j}.npz')['mom'] for j in range(128)])
    p=np.stack([np.load(d/f'p{j}.npy') for j in range(128)])
    assert len(z)==640
    save(root/'results/fidelity.npz',Z=z,dZ=[],moments=w,paths=p)
if __name__=='__main__':
    if sys.argv[1]=='trace':
        os.chdir(root/'mf')
        for i in range(4): trace_batch(i)
    elif sys.argv[1]=='collect':collect()
    elif sys.argv[1] in ('resid','mid'):residuals(sys.argv[1],int(sys.argv[2]))
