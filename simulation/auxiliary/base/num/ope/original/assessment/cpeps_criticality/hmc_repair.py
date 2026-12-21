"""Frozen-state paired HMC repair with atomic chunk and RNG checkpoints.

Only the frozen PersistentHMC integrator/target is reused. Shared full-mode
momenta, uniforms, and trajectory lengths give a valid coupling of two
separately Metropolis-corrected targets. No Gaussian energy control is used.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,json,time
import numpy as np
from engine_core import (HERE,BASE,read,sha,digest,canon,normalize,jsonable,
    atomic_json,from_record,evaluator,source_dependencies)
from optimizer_sampling import PersistentHMC

def atomic_npz(path,**arrays):
    path=Path(path);temporary=path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,**arrays);temporary.replace(path)

class PairedHMC:
    def __init__(self,states,*,chains,seed,common_n=625,step_size=.25,trajectory_steps=8):
        self.states=normalize(states);self.chains=int(chains);self.common_n=int(common_n)
        self.trajectory_steps=int(trajectory_steps);self.total_trajectories=0
        if len(states) not in (1,2):raise ValueError('One or two frozen targets required')
        if any(float(s['model']['physical']['R'])==5 for s in states):raise ValueError('R5 is reserved')
        if len(states)==2:
            for k in ('Hamiltonian','theta','omega','coefficients'):
                if canon(states[0][k])!=canon(states[1][k]):raise ValueError('Paired cutoff targets differ in '+k)
        seeds=np.random.SeedSequence(int(seed)).spawn(self.chains+1)
        self.rngs=[np.random.default_rng(s) for s in seeds[:-1]]
        self.schedule_rng=np.random.default_rng(seeds[-1]);self.samplers=[]
        initial=np.stack([r.normal(size=(2,2,self.common_n)) for r in self.rngs])
        initial[:,0,:,0]*=np.linspace(.5,2.,self.chains)[:,None]
        for state in states:
            model,theta=from_record(state['model'])
            if model.n>self.common_n or model.channels!=2:raise ValueError('Invalid common coordinate dimension')
            sampler=PersistentHMC(model,theta,chains=self.chains,seed=int(seed),
                step_size=step_size,trajectory_steps=trajectory_steps)
            sampler.z=initial[...,:model.n].copy();sampler.set_theta(theta)
            self.samplers.append(sampler)
    def trajectory(self,steps=None):
        if steps is None:
            steps=int(self.schedule_rng.integers(max(2,self.trajectory_steps-2),self.trajectory_steps+3))
        momentum=np.stack([r.normal(size=(2,2,self.common_n)) for r in self.rngs])
        uniform=np.array([r.random() for r in self.rngs]);records=[]
        for sampler in self.samplers:
            q=sampler.z.copy();p=momentum[...,:sampler.model.n].copy()
            old_h=.5*np.sum(q*q+p*p,axis=(1,2,3))+sampler.action
            h=sampler.step_size;p-=.5*h*sampler.gradient;cosine,sine=np.cos(h),np.sin(h)
            with np.errstate(over='ignore',invalid='ignore'):
                for i in range(steps):
                    oldq=q;q=cosine*q+sine*p;p=cosine*p-sine*oldq
                    action,gradient=sampler.model.action_and_grad_z(q,sampler.theta)
                    p-=h*(.5 if i==steps-1 else 1.)*gradient
                delta=.5*np.sum(q*q+p*p,axis=(1,2,3))+action-old_h
                probability=np.where(np.isfinite(delta),np.exp(np.minimum(0.,-delta)),0.)
            accepted=uniform<probability;mask=accepted[:,None,None,None]
            sampler.z=np.where(mask,q,sampler.z)
            sampler.gradient=np.where(mask,gradient,sampler.gradient)
            sampler.action=np.where(accepted,action,sampler.action)
            sampler.total_trajectories+=1
            records.append(dict(accepted=accepted,probability=probability,delta=delta))
        self.total_trajectories+=1;return records
    def state_dict(self):
        return dict(total_trajectories=self.total_trajectories,
            rng_states=[r.bit_generator.state for r in self.rngs],
            schedule_rng_state=self.schedule_rng.bit_generator.state,
            samplers=[s.state_dict() for s in self.samplers])
    def load_state(self,record):
        if len(record['samplers'])!=len(self.samplers):raise ValueError('Checkpoint target count changed')
        for r,st in zip(self.rngs,record['rng_states']):r.bit_generator.state=st
        self.schedule_rng.bit_generator.state=record['schedule_rng_state']
        for sampler,st in zip(self.samplers,record['samplers']):sampler.load_state(st)
        self.total_trajectories=int(record['total_trajectories'])

def dependencies():
    out=source_dependencies()
    for p in [Path(__file__),BASE/'vendor/optimizer_sampling.py',BASE/'vendor/general_aux_hmc.py']:
        out[str(p.relative_to(HERE.parent))]=sha(p)
    return out

def make_manifest(states,directory,*,seed,chains=4,burn=512,adapt=256,draws=1024,
                  chunk=64,common_n=625,step_size=.25,trajectory_steps=8,cpu_limit=1200):
    if not 0<=adapt<=burn:raise ValueError('Adaptation must be confined to burn')
    directory=Path(directory)
    if not directory.is_absolute():directory=HERE.parent/directory
    relative_directory=directory.resolve().relative_to(HERE.parent.resolve())
    return normalize(dict(kind='paired_frozen_state_base_target_HMC_v1',states=states,
      state_sha256=[digest(s) for s in states],directory=str(relative_directory),
      seed=int(seed),chains=int(chains),burn=int(burn),adapt=int(adapt),draws=int(draws),chunk=int(chunk),
      common_n=int(common_n),step_initial=float(step_size),trajectory_steps=int(trajectory_steps),
      cpu_limit_seconds=float(cpu_limit),cpu_reserve_seconds=25.,angles=[np.pi/3,np.pi],
      source_dependencies=dependencies(),coupling='Shared full-mode momenta, per-chain uniforms and trajectory schedule; separate exact Metropolis corrections',
      target='exp(-z.z/2-S_theta(z)); fixed physical source norm reweighted analytically',
      Gaussian_controls_excluded=True,fixed_coefficients=True,
      chain_roles={'0':'fit cohort','1':'fit cohort','2':'confirmation cohort','3':'confirmation cohort'},
      role='Contraction repair only; frozen warm state is not a certified ground state',R5_used=False))

def _save_checkpoint(pair,out,manifest,progress,started,previous_cpu):
    st=pair.state_dict();arrays={}
    for j,s in enumerate(st['samplers']):arrays['z_'+str(j)]=s.pop('z')
    arrays['state_json']=np.array(canon(st))
    name=f"checkpoint_b{progress['burn_completed']:05d}_d{progress['draws_completed']:06d}.npz"
    path=out/name;atomic_npz(path,**arrays)
    pointer=dict(progress,checkpoint=name,checkpoint_sha256=sha(path),
      manifest_sha256=digest(manifest),cpu_seconds=previous_cpu+time.process_time()-started,
      final_step_sizes=[s.step_size for s in pair.samplers])
    atomic_json(out/'STATE.json',pointer)
    return pointer

def _load_checkpoint(pair,out,pointer):
    path=out/pointer['checkpoint']
    if sha(path)!=pointer['checkpoint_sha256']:raise RuntimeError('Chain/RNG checkpoint hash mismatch')
    with np.load(path,allow_pickle=False) as f:
        st=json.loads(str(f['state_json']))
        for j,s in enumerate(st['samplers']):s['z']=f['z_'+str(j)].copy()
    pair.load_state(st)
    for ch in pointer['chunks']:
        if sha(out/ch['file'])!=ch['sha256']:raise RuntimeError('Observation/sample chunk hash mismatch')

def run_manifest(manifest_path):
    manifest_path=Path(manifest_path);manifest=read(manifest_path)
    if manifest['source_dependencies']!=dependencies():raise RuntimeError('Frozen HMC implementation hashes changed')
    if manifest['state_sha256']!=[digest(s) for s in manifest['states']]:raise RuntimeError('Frozen state identity changed')
    relative=Path(manifest['directory'])
    if relative.is_absolute():raise ValueError('HMC output directory must be relative to the project root')
    out=(HERE.parent/relative).resolve();out.relative_to(HERE.parent.resolve())
    out.mkdir(parents=True,exist_ok=True)
    own=out/'MANIFEST.json'
    if own.exists():
        if read(own)!=manifest:raise RuntimeError('HMC manifest changed')
    else:atomic_json(own,manifest)
    started=time.process_time();previous_cpu=0.
    pair=PairedHMC(manifest['states'],chains=manifest['chains'],seed=manifest['seed'],
      common_n=manifest['common_n'],step_size=manifest['step_initial'],trajectory_steps=manifest['trajectory_steps'])
    progress=dict(status='running',burn_completed=0,draws_completed=0,chunks=[],
      mixing_established=False,physical_claim_allowed=False)
    pointer_path=out/'STATE.json'
    if pointer_path.exists():
        pointer=read(pointer_path)
        if pointer['manifest_sha256']!=digest(manifest):raise RuntimeError('HMC checkpoint manifest changed')
        _load_checkpoint(pair,out,pointer);previous_cpu=pointer['cpu_seconds']
        progress={k:pointer[k] for k in progress}
        if progress['status']=='complete':return pointer
    def budget():return previous_cpu+time.process_time()-started>=manifest['cpu_limit_seconds']-manifest['cpu_reserve_seconds']
    while progress['burn_completed']<manifest['burn']:
        stop=min(manifest['burn'],progress['burn_completed']+manifest['chunk'])
        while progress['burn_completed']<stop:
            if budget():
                progress['status']='CPU_limit_before_completion'
                return _save_checkpoint(pair,out,manifest,progress,started,previous_cpu)
            i=progress['burn_completed'];info=pair.trajectory()
            if i<manifest['adapt']:
                accept=min(float(x['probability'].mean()) for x in info)
                h=float(np.clip(pair.samplers[0].step_size*np.exp(.5*(accept-.85)/np.sqrt(i+10)),.005,.65))
                for s in pair.samplers:s.step_size=h
            progress['burn_completed']+=1
        pointer=_save_checkpoint(pair,out,manifest,progress,started,previous_cpu)
        print(canon(dict(phase='burn',burn=progress['burn_completed'],cpu_seconds=pointer['cpu_seconds'])),flush=True)
    observers=[evaluator(s,order=192,angles=manifest['angles']) for s in manifest['states']]
    while progress['draws_completed']<manifest['draws']:
        if budget():
            progress['status']='CPU_limit_before_completion'
            return _save_checkpoint(pair,out,manifest,progress,started,previous_cpu)
        count=min(manifest['chunk'],manifest['draws']-progress['draws_completed'])
        z=[[] for _ in pair.samplers];actions=[[] for _ in pair.samplers]
        accepted=[[] for _ in pair.samplers];probability=[[] for _ in pair.samplers];nonfinite=[0]*len(z)
        for i in range(count):
            info=pair.trajectory()
            for j,(s,r) in enumerate(zip(pair.samplers,info)):
                z[j].append(s.z.copy());actions[j].append(s.action.copy())
                accepted[j].append(r['accepted']);probability[j].append(r['probability'])
                nonfinite[j]+=int(np.count_nonzero(~np.isfinite(r['delta'])))
            if budget():break
        count=len(z[0]);payload={};meta=[]
        for j,(state,ev) in enumerate(zip(manifest['states'],observers)):
            samples=np.array(z[j]);flat=samples.reshape(-1,*samples.shape[2:])
            rows=ev.direct_rows(flat);mats=rows['matrices'].reshape(count,manifest['chains'],len(rows['matrix_names']),len(state['omega']),len(state['omega']))
            c=np.asarray(state['coefficients'])
            suff=np.einsum('i,bcqij,j->bcq',c,mats,c)
            payload.update({'samples_'+str(j):samples,'sufficient_'+str(j):suff,
              'matrix_chain_sum_'+str(j):mats.sum(axis=0),
              'action_'+str(j):np.array(actions[j]),
              'zero_proxy_'+str(j):rows['physical_x_mean'].reshape(count,manifest['chains'])})
            meta.append(dict(matrix_names=rows['matrix_names'],acceptance_by_chain=np.mean(accepted[j],axis=0),
              acceptance_probability_by_chain=np.mean(probability[j],axis=0),nonfinite_proposals_rejected=nonfinite[j],
              matrices_are_base_HMC_expectations=True,Gaussian_controls_excluded=True))
        payload['metadata_json']=np.array(canon(meta));first=progress['draws_completed']
        name=f'chunk_{first:06d}_{first+count:06d}.npz';atomic_npz(out/name,**payload)
        progress['draws_completed']+=count
        progress['chunks'].append(dict(file=name,sha256=sha(out/name),first=first,count=count))
        progress['status']='complete' if progress['draws_completed']==manifest['draws'] else 'running'
        pointer=_save_checkpoint(pair,out,manifest,progress,started,previous_cpu)
        print(canon(dict(phase='measure',draws=progress['draws_completed'],cpu_seconds=pointer['cpu_seconds'],status=pointer['status'])),flush=True)
    return pointer

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);args=ap.parse_args()
    print(canon(run_manifest(args.manifest)),flush=True)
