"""Restartable, parallel per-scramble source-matrix jobs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys,json,time,hashlib,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t as student
from fixed_h import ROOT
sys.path.insert(0,str(ROOT/'engine'))
from source_matrix import SourceMatrixEvaluator,checkpoint_sample,atomic_json,pool,solve,predict
from general_auxiliary import FullControlSOS
from general_response import ResponseOptimizedSOS

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def from_record(record):
    if record['model_class']=='ResponseOptimizedSOS':return ResponseOptimizedSOS.from_record(record)
    return FullControlSOS.from_record(record)

def task(job):
    start=time.process_time();record,theta,omega,power,seed,order,angles,c,path=job
    m,_=from_record(record);e=SourceMatrixEvaluator(m,np.array(theta),omega,order=order,angles=angles)
    existed=Path(path).exists()
    r=checkpoint_sample(e,power,seed,path,coefficients=c)
    # Keep each successful sample immutable. CPU cost has its own receipt.
    cp=Path(path).with_suffix('.cpu.json')
    if not existed:atomic_json(cp,{'cpu_seconds':time.process_time()-start,'sample_file_sha256':sha(path)})
    return r

def jobs(record,theta,omega,power,seeds,order,directory,*,c=None,angles=None,workers=4):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    payload=[(record,np.asarray(theta).tolist(),np.asarray(omega).tolist(),power,int(seed),order,angles,None if c is None else np.asarray(c).tolist(),str(directory/f'scramble_{j:02d}.json')) for j,seed in enumerate(seeds)]
    if workers==1:return [task(j) for j in payload]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as ex:return list(ex.map(task,payload))

def group_jobs(groups,workers=4):
    payload=[];length=[]
    for record,theta,omega,power,seeds,order,directory,c in groups:
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True);length.append(len(seeds))
        payload += [(record,np.asarray(theta).tolist(),np.asarray(omega).tolist(),power,int(seed),order,None,None if c is None else np.asarray(c).tolist(),str(directory/f'scramble_{j:02d}.json')) for j,seed in enumerate(seeds)]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as ex:results=list(ex.map(task,payload))
    out=[];i=0
    for n in length:out.append(results[i:i+n]);i+=n
    return out

def summary(x):
    x=np.asarray(x,float);n=len(x);mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(n));h=float(student.ppf(.975,n-1)*se)
    return {'mean':mean,'SE':se,'interval95':[mean-h,mean+h],'replicates':n}

def predictions(rows,c):return [predict(r,c) for r in rows]

def compare(old,cold,new,cnew):
    a=predictions(old,cold);b=predictions(new,cnew);keys=a[0].keys()
    return {'old':{k:summary([v[k] for v in a]) for k in keys},'new':{k:summary([v[k] for v in b]) for k in keys},'paired':{k:summary([w[k]-v[k] for v,w in zip(a,b)]) for k in keys},'old_rows':a,'new_rows':b,'minimum_source_ess_fraction':min(r['source_diagnostics']['ess_fraction'] for r in old+new)}

def stage_cpu(directory):
    return sum(read(p)['cpu_seconds'] for p in Path(directory).rglob('*.cpu.json'))
