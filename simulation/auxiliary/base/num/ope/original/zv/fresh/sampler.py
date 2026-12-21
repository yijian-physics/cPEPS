"""Independent paired HMC for the frozen R=4 source-estimator evaluation.
Run from the extracted source-algorithm checkpoint root or set CPEPS_ROOT.
"""
from pathlib import Path
import os,sys,time,json,hashlib
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('CPEPS_ROOT','.')).resolve()
sys.path.insert(0,str(ROOT/'cpeps_criticality'))
from hmc_repair import PairedHMC,atomic_npz
from engine_core import canon,digest,sha,atomic_json
source=ROOT/'cpeps_criticality/descent_followup/fresh_hmc/MANIFEST.json'
states=json.loads(source.read_text())['states']
class SeparableField:
    """Same (2L+1) x (4L+1) spherical quadrature, split by m and phase."""
    def __init__(self,m):
        L=m.L
        w=2*L+1
        n=4*L+1
        b=np.zeros((w,L+1,w))
        ix=np.full((w,L+1),m.n,dtype=int)
        for l in range(L+1):
            for k in range(2*l+1):
                # Cosine and sine rows have the same polar part.
                idx=l*l+k
                b[k,l]=m.Y[idx-int(k>0 and k%2==0),::n]
                ix[k,l]=idx
        a=np.arange(n)*2*np.pi/n
        trig=np.ones((w,n))
        for j in range(1,L+1):
            trig[2*j-1]=np.cos(j*a)
            trig[2*j]=np.sin(j*a)
        self.b=b
        self.trig=trig
        self.ix=ix
        self.rev=np.argsort(ix.ravel())[:m.n]
        self.w=w
        self.n=n
    def to_grid(self,q):
        flat=q.reshape(-1,q.shape[-1])
        grouped=np.pad(flat,((0,0),(0,1)))[:,self.ix].transpose(1,0,2)
        polar=(grouped@self.b).transpose(1,2,0)
        return (polar@self.trig).reshape(*q.shape[:-1],-1)
    def from_grid(self,g):
        grouped=(g.reshape(-1,self.w,self.n)@self.trig.T).transpose(2,0,1)
        blocks=(grouped@self.b.transpose(0,2,1)).transpose(1,0,2)
        return blocks.reshape(len(blocks),-1)[:,self.rev].reshape(*g.shape[:-1],-1)
class BinaryAction:
    def __init__(self,model,theta):
        self.theta=np.array(theta)
        model.freeze_parameters(theta)
        m=model.inner
        t=model.split(theta)[0]
        a=m.gaussian(t[0])
        self.plus=a['chol']/np.sqrt(2.)
        self.minus=a['minus_chol']/np.sqrt(2.)
        self.maps=SeparableField(m)
        self.weights=m.w
        self.n=m.n
        x,y=m.directions.T
        k=m.action_coefficients(t)[:m.ndirections]/(24*m.beta**4)
        c=m.direction_covariances
        self.poly=k@np.stack([x**4,4*x**3*y,6*x*x*y*y,4*x*y**3,y**4,-6*c*x*x,-12*c*x*y,-6*c*y*y],axis=1)
    def __call__(self,z,theta):
        if not np.array_equal(theta,self.theta):raise ValueError('Fixed tensors only')
        t=np.einsum('nij,bjn->bin',self.plus,z[:,0])
        d=np.einsum('nij,bjn->bin',self.minus,z[:,1])
        x,y=self.maps.to_grid(np.stack([t+d,t-d],axis=1)).transpose(2,0,1,3)
        a,b,c,d0,e,f,g,h=self.poly
        xx=x*x;xy=x*y;yy=y*y
        dx=x*(4*a*xx+3*b*xy+2*c*yy)+d0*y*yy
        dy=b*x*xx+y*(2*c*xx+3*d0*xy+4*e*yy)
        # Euler identity for the quartic part.
        S=(.25*(x*dx+y*dy)+f*xx+g*xy+h*yy)@self.weights
        grad=self.maps.from_grid(np.stack([dx+2*f*x+g*y,dy+g*x+2*h*y],axis=2)*self.weights)
        gz=np.empty_like(z)
        gz[:,0]=np.einsum('nij,bin->bjn',self.plus,grad[:,0]+grad[:,1])
        gz[:,1]=np.einsum('nij,bin->bjn',self.minus,grad[:,0]-grad[:,1])
        return S.sum(1),gz
def make_pair():
    return PairedHMC(states,chains=4,seed=6026121212,common_n=625,step_size=.25,trajectory_steps=8)
def verify(pair):
    results={}
    gen=np.random.default_rng(12651024)
    for s in pair.samplers:
        model,theta=s.model,s.theta
        force=BinaryAction(model,theta)
        errors=[]
        for scale in [.25,1.,1.5,2.]:
            z=gen.normal(size=s.z.shape)*scale
            S,D=force(z,theta)
            S0,D0=model.action_and_grad_z(z,theta)
            errS=np.max(abs(S-S0)/(1+abs(S0)))
            errD=np.max(abs(D-D0)/(1+abs(D0)))
            errors.append([errS,errD])
        if np.max(errors)>1.e-9: raise ValueError(errors)
        results[str(model.L)]={'max_scaled_action_gradient_errors':np.max(errors,axis=0).tolist()}
        s.model.action_and_grad_z=force
        s.set_theta(theta)
    return results
if __name__=='__main__' and '--benchmark' in sys.argv:
    p=make_pair()
    print(verify(p),flush=True)
    for s in p.samplers:
        a=time.perf_counter()
        for i in range(50):s.model.action_and_grad_z(s.z,s.theta)
        print('ms per force',s.model.L,(time.perf_counter()-a)*20,flush=True)
def freeze():
    original=json.loads(source.read_text())
    assert original['state_sha256']==[digest(s) for s in states]
    for i,s in enumerate(states):
        pp=s['physical_parameters']
        assert pp['R']==4 and s['model']['L']==(16,24)[i] and pp['g']==68 and pp['Lambda']==4
        assert abs(pp['actual_normal_ordered_mass']-.46346000205989824)<1e-13
        assert abs(s['model']['physical']['r']-.46346000205989824)<1e-13
    for file,h in original['source_dependencies'].items():
        if sha(ROOT/file)!=h:raise RuntimeError('Dependency mismatch '+file)
    manifest=dict(seed=6026121212,chains=4,trajectory_steps=8,trajectory_steps_jitter=2,
        common_n=625,initial_step=.25,burn=512,adapt=256,measured_draws=1024,block=128,
        state_sha256=original['state_sha256'],source_manifest_sha256=sha(source),
        sampler_sha256=sha(Path(__file__)),R5_used=False,
        purpose='New independent evaluation of frozen R4 g=68 baseline at L16 and L24. No training.',
        rng='NumPy SeedSequence(seed).spawn(5), four independent chains with shared schedule; paired L.',
        base='exp(-z.z/2-S(z)), no source norm; analytic source weighting handled separately.',
        chronology='time index, chain index, plus/minus, channel, harmonic; all rejections retained',
        L=[16,24],step_rule='During adaptation use min(mean acceptance over chains per L), target .85, inherited update',
        fixed_burn_after_adaptation=256, physical_parameters=states[0]['physical_parameters'])
    mp=HERE/'MANIFEST.json'
    if mp.exists():
        if json.loads(mp.read_text())!=manifest:raise RuntimeError('Frozen specification changed')
    else:atomic_json(mp,manifest)
    return manifest
def run():
    spec=freeze()
    final=HERE/'samples.npz'
    if (HERE/'receipt.json').exists():
        receipt=json.loads((HERE/'receipt.json').read_text())
        if digest(spec)!=receipt['manifest_sha256'] or sha(final)!=receipt['samples_sha256']:
            raise RuntimeError('Completed cohort identity changed')
        print('Completed cohort verified without rerun.')
        return
    start=time.process_time()
    pair=make_pair()
    errors=verify(pair)
    out=HERE/'checkpoints'
    out.mkdir(exist_ok=True)
    progress=out/'state.json'
    done=0;chunks=[];old_cpu=0.
    if progress.exists():
        st=json.loads(progress.read_text())
        if st['manifest_sha256']!=digest(spec):raise RuntimeError('Specification hash mismatch')
        chunks=st['chunks']
        old_cpu=st['cpu_seconds']
        for i,ch in enumerate(chunks):
            assert sha(out/ch['file'])==ch['sha256'] and ch['first']==128*i
        with np.load(out/chunks[-1]['file'],allow_pickle=False) as d:
            state=json.loads(str(d['state']))
            for i,s in enumerate(state['samplers']):
                s['z']=d['z_'+str(i)]
            pair.load_state(state)
        done=pair.total_trajectories
        assert done==128*len(chunks)
    for first in range(done,1536,128):
        observations=[[],[]];accepts=[[],[]];probs=[[],[]];actions=[[],[]]
        nonfinite=[[],[]]
        for k in range(first,first+128):
            info=pair.trajectory()
            if k<256:
                a=min(float(t['probability'].mean()) for t in info)
                step=float(np.clip(pair.samplers[0].step_size*np.exp(.5*(a-.85)/np.sqrt(k+10)),.005,.65))
                for s in pair.samplers:s.step_size=step
            if k>=512:
                for j,(s,r) in enumerate(zip(pair.samplers,info)):
                    observations[j].append(s.z.copy())
                    accepts[j].append(r['accepted'])
                    probs[j].append(r['probability'])
                    actions[j].append(s.action.copy())
                    nonfinite[j].append(~np.isfinite(r['delta']))
        state=pair.state_dict()
        payload={'z_'+str(i):s.pop('z') for i,s in enumerate(state['samplers'])}
        if first>=512:
            for i in range(2):
                for key,items in [('samples',observations),('action',actions),('accepted',accepts),
                                  ('probability',probs),('nonfinite_trial',nonfinite)]:
                    payload[key+'_'+str(i)]=np.array(items[i])
        path=out/f'block_{first:04d}.npz'
        atomic_npz(path,**payload,state=np.array(canon(state)))
        chunks.append(dict(first=first,count=128,file=path.name,sha256=sha(path)))
        atomic_json(progress,dict(chunks=chunks,manifest_sha256=digest(spec),cpu_seconds=old_cpu+time.process_time()-start))
        print('Completed',first+128,'of 1536 time points',flush=True)
    keys=[k+'_'+str(i) for i in range(2) for k in ['samples','action','accepted','probability','nonfinite_trial']]
    arrays={k:[] for k in keys}
    for ch in chunks[4:]:
        path=out/ch['file']
        assert sha(path)==ch['sha256']
        with np.load(path,allow_pickle=False) as rec:
            for k in keys:arrays[k].append(rec[k])
    arrays={k:np.concatenate(v) for k,v in arrays.items()}
    for i,n in enumerate((289,625)):
        assert arrays['samples_'+str(i)].shape==(1024,4,2,2,n)
    meta=dict(spec=spec,manifest_sha256=digest(spec),force_validation=errors,
              step_sizes=[s.step_size for s in pair.samplers],final_rng_state_excluding_z=state)
    atomic_npz(final,**arrays,metadata_json=np.array(canon(meta)))
    atomic_json(HERE/'receipt.json',dict(manifest_sha256=digest(spec),force_validation=errors,
        samples_sha256=sha(final),array_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()},
        cpu_seconds=old_cpu+time.process_time()-start,completed_draws=1024,chains=4))
    print('Blinded independent HMC cohort complete.',flush=True)
if __name__=='__main__' and '--benchmark' not in sys.argv:
    run()
