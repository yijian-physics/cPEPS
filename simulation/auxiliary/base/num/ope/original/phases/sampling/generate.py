"""Paired, fixed-target cPEPS HMC with exact binary-quartic action and force.

Examples:
  python3 -B phases/sampling/generate.py --states states.json --out work --seed 123 --steps 1024 --burn 256
  python3 -B phases/sampling/generate.py states.json work 123 1024 256
"""
from pathlib import Path
import argparse, hashlib, json, os, sys, time, shutil
for setting in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[setting]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
def _root():
    paths=[Path(os.environ.get('CPEPS_ROOT','.')),HERE.parents[1]/'assessment',Path('assessment')]
    for root in paths:
        if (root/'cpeps_criticality/engine_core.py').is_file():return root.resolve()
    raise FileNotFoundError('Set CPEPS_ROOT to the extracted source-algorithm checkpoint')
ROOT=_root()
sys.path.insert(0,str(ROOT/'cpeps_criticality'))
from hmc_repair import PairedHMC,PersistentHMC,from_record,canon,atomic_json,digest,dependencies

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while data:=f.read(1024**2):h.update(data)
    return h.hexdigest()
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
        m=getattr(model,'inner',model)
        t=model.split(theta)[0] if hasattr(model,'inner') else theta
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

class Coupled(PairedHMC):
    """Each Metropolis kernel uses its own force and acceptance calculation."""
    def __init__(self,states,seed):
        self.states=states
        self.chains=4
        self.trajectory_steps=8
        self.total_trajectories=0
        self.common_n=max((s['model']['L']+1)**2 for s in states)
        streams=np.random.SeedSequence(int(seed)).spawn(self.chains+1)
        self.rngs=[np.random.default_rng(s) for s in streams[:-1]]
        self.schedule_rng=np.random.default_rng(streams[-1])
        z0=np.stack([r.normal(size=(2,2,self.common_n)) for r in self.rngs])
        z0[:,0,:,0]*=np.linspace(.5,2.,self.chains)[:,None]
        self.samplers=[]
        self.checks={}
        for state in states:
            model,default=from_record(state['model'])
            L=state['model']['L']
            theta=np.array(state.get('theta',default),dtype=float)
            if model.channels!=2 or model.L!=L or model.n!=(L+1)**2:
                raise ValueError('Invalid binary-field model or auxiliary cutoff')
            if not np.all(np.isfinite(theta)) or theta.shape!=np.asarray(default).shape:
                raise ValueError('Invalid tensor parameter vector')
            if abs(model.p.R-state['model']['physical']['R'])>1e-13:
                raise ValueError('Inconsistent physical radius')
            fast=BinaryAction(model,theta)
            gen=np.random.default_rng(12651024+L)
            errs=[]
            for scale in [.25,1.,1.5,2.]:
                z=gen.normal(size=(4,2,2,model.n))*scale
                S,D=fast(z,theta)
                S0,D0=model.action_and_grad_z(z,theta)
                errs.append([np.max(abs(S-S0)/(1+abs(S0))),np.max(abs(D-D0)/(1+abs(D0)))])
            if not np.all(np.isfinite(errs)) or np.max(errs)>1e-9:
                raise ValueError(f'L{L} optimized force failed oracle {errs}')
            self.checks[str(L)]=dict(max_scaled_action_gradient_errors=np.max(errs,axis=0).tolist(),
                used_theta=theta.tolist(),theta_differs_from_serialized_model=not np.array_equal(theta,default))
            model.action_and_grad_z=fast
            sampler=PersistentHMC(model,theta,chains=4,seed=int(seed),step_size=.25,trajectory_steps=8)
            sampler.z=z0[...,:model.n].copy()
            sampler.set_theta(theta)
            # Dense angular grids are needed only for checking the original force.
            core=getattr(model,'inner',model)
            if 'Y' in vars(core):core.Y=None
            self.samplers.append(sampler)

def spec_for(states,seed,steps,burn):
    if not isinstance(states,list) or not 1<=len(states)<=3:raise ValueError('Provide JSON array of 1 to 3 states')
    L=[int(s['model']['L']) for s in states]
    R=[float(s['model']['physical']['R']) for s in states]
    if min(L)<1 or len(set(L))!=len(L) or len(set(R))!=1 or R[0]<=0:raise ValueError('Require distinct L and common positive R')
    if R[0]==5:raise ValueError('R=5 reserved')
    if seed<0 or steps<=0 or steps%64 or burn<0:raise ValueError('Check seed, steps (positive multiple of 64), burn')
    return dict(version=1,L=L,R=R[0],seed=seed,steps=steps,burn=burn,adapt=min(256,burn//2),
        chains=4,common_n=(max(L)+1)**2,block=64,
        state_sha256=[digest(s) for s in states],states=states,
        script_sha256=file_sha(__file__),engine_sha256=digest(dependencies()),
        numpy_version=np.__version__,initial_step=.25,trajectory_steps=[6,10],
        adaptation='during first min(256,burn//2) only, worst L mean acceptance target .85',
        density='exp(-z.z/2 - S_theta); top-level theta, source factors and physical insertions excluded',
        stream='SeedSequence(seed).spawn(5), four momentum/uniform streams plus schedule; all paired across L',
        axes=['time','chain','plus_minus','channel','harmonic'],R5_used=False)

def checked_end(out,spec):
    h=digest(spec)
    rec=json.loads((out/'receipt.json').read_text())
    if rec['manifest_sha256']!=h or rec['steps']!=spec['steps']:raise RuntimeError('Receipt mismatch')
    for L in spec['L']:
        meta=rec['files'][str(L)]
        path=out/f'samples_L{L}.npy'
        if meta['sha256']!=file_sha(path):raise RuntimeError(f'File hash mismatch for L{L}')
        a=np.load(path,allow_pickle=False,mmap_mode='r')
        if a.shape!=(spec['steps'],4,2,2,(L+1)**2) or a.dtype!=np.float64:raise RuntimeError('Sample shape mismatch')
    return rec

def generate(states,out,seed,steps,burn=256):
    start=time.process_time();start_wall=time.perf_counter()
    out=Path(out).resolve()
    spec=spec_for(states,int(seed),int(steps),int(burn))
    h=digest(spec)
    out.mkdir(parents=True,exist_ok=True)
    mp=out/'MANIFEST.json';pp=out/'progress.json';receipt=out/'receipt.json'
    Ls=spec['L']
    paths=[out/f'samples_L{L}.npy' for L in Ls]
    if mp.exists():
        if digest(json.loads(mp.read_text()))!=h:raise RuntimeError('Manifest changed. Choose a fresh output directory.')
    else:
        if any(p.exists() for p in paths+[pp,receipt]):raise FileExistsError('Unrecognized data in output directory')
        atomic_json(mp,spec)
    if receipt.exists():
        print('Reusing completed, hash-verified cohort',flush=True)
        return checked_end(out,spec)
    pair=Coupled(states,seed)
    progress=json.loads(pp.read_text()) if pp.exists() else None
    if progress and progress['manifest_sha256']!=h:raise RuntimeError('Progress mismatch')
    need=sum(8*steps*4*2*2*(L+1)**2+512 for L in Ls)
    if not progress and shutil.disk_usage(out).free+sum(p.stat().st_size for p in paths if p.exists())<need:
        raise OSError('Insufficient space for raw NPY output')
    arrays=[np.lib.format.open_memmap(p,mode='r+' if progress else 'w+',dtype=np.float64,
        shape=(steps,4,2,2,(L+1)**2)) for L,p in zip(Ls,paths)]
    stats=np.zeros((len(Ls),3,4))
    done=0;chunks=[];cpu_offset=0.;wall_offset=0.
    if progress:
        done=progress['done'];chunks=progress['chunks'];stats[:]=progress['stats']
        assert done==64*len(chunks) and done<=steps
        for i,ch in enumerate(chunks):
            for j,a in enumerate(arrays):
                if hashlib.sha256(a[i*64:i*64+64]).hexdigest()!=ch[j]:raise RuntimeError('Corrupt earlier block')
        st=progress['state']
        for j,s in enumerate(st['samplers']):s['z']=arrays[j][done-1].copy()
        pair.load_state(st)
        assert pair.total_trajectories==burn+done
        cpu_offset=progress['cpu_seconds'];wall_offset=progress['wall_seconds']
    else:
        for i in range(burn):
            info=pair.trajectory()
            if i<spec['adapt']:
                accept=min(float(t['probability'].mean()) for t in info)
                step=float(np.clip(pair.samplers[0].step_size*np.exp(.5*(accept-.85)/np.sqrt(i+10)),.005,.65))
                for s in pair.samplers:s.step_size=step
        print(f'Burn complete at R{spec["R"]} L{Ls}, {burn} time rows',flush=True)
    for first in range(done,steps,64):
        for k in range(first,first+64):
            info=pair.trajectory()
            for j,(s,r) in enumerate(zip(pair.samplers,info)):
                arrays[j][k]=s.z
                stats[j,0]+=r['accepted'];stats[j,1]+=r['probability'];stats[j,2]+=~np.isfinite(r['delta'])
        state=pair.state_dict()
        for s in state['samplers']:del s['z']
        for a in arrays:a.flush()
        chunks.append([hashlib.sha256(a[first:first+64]).hexdigest() for a in arrays])
        done=first+64
        atomic_json(pp,dict(manifest_sha256=h,done=done,chunks=chunks,stats=stats,state=state,
                         cpu_seconds=cpu_offset+time.process_time()-start,wall_seconds=wall_offset+time.perf_counter()-start_wall))
        if done%256==0 or done==steps:print(f'Measured {done}/{steps}',flush=True)
    files={str(L):dict(file=path.name,sha256=file_sha(path),bytes=path.stat().st_size,
        shape=list(arrays[j].shape),dtype='float64',state_sha256=spec['state_sha256'][j],
        acceptance_by_chain=(stats[j,0]/steps).tolist(),probability_by_chain=(stats[j,1]/steps).tolist(),
        nonfinite_proposals_rejected_by_chain=stats[j,2].astype(int).tolist())
        for j,(L,path) in enumerate(zip(Ls,paths))}
    rec=dict(manifest_sha256=h,files=files,seed=seed,steps=steps,burn=burn,chains=4,L=Ls,
             status='complete',force_validation=pair.checks,final_step_sizes=[s.step_size for s in pair.samplers],
             cpu_seconds=cpu_offset+time.process_time()-start,wall_seconds=wall_offset+time.perf_counter()-start_wall,
             progress_sha256=file_sha(pp),R5_used=False)
    atomic_json(receipt,rec)
    return rec

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('positional',nargs='*')
    ap.add_argument('--states','--states-json',type=Path)
    ap.add_argument('--out','--directory',type=Path)
    ap.add_argument('--seed',type=int)
    ap.add_argument('--steps','--draws',type=int)
    ap.add_argument('--burn',type=int,default=256)
    args=ap.parse_args()
    if args.positional:
        if len(args.positional) not in [4,5]:ap.error('Expected states.json out seed steps [burn]')
        args.states=Path(args.positional[0]);args.out=Path(args.positional[1])
        args.seed=int(args.positional[2]);args.steps=int(args.positional[3])
        if len(args.positional)==5:args.burn=int(args.positional[4])
    if any(getattr(args,k) is None for k in ('states','out','seed','steps')):ap.error('Missing required argument')
    rec=generate(json.loads(args.states.read_text()),args.out,args.seed,args.steps,args.burn)
    print(canon({k:rec[k] for k in ('status','L','steps','chains','cpu_seconds','wall_seconds')}),flush=True)
