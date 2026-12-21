"""Frozen physical Hamiltonian and reusable cPEPS constructors for this stage."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
from family_refinement import physical_at
from general_auxiliary import FullControlSOS

RBAR=.39721969484937203
XI=.13230115696998754
LAMBDA=4.
MU=.5
G=68.

def physical(R=2.):
    if R==5: raise ValueError('R=5 remains reserved in this campaign')
    return physical_at(float(R),0,RBAR+XI/float(R)**2,Lam=LAMBDA,mu=MU,g=G)

def model(L=8,R=2.,projected=False):
    p=physical(R)
    m=FullControlSOS(p=p,L=L,beta=4.,specs=[('single',4.),('single',16.)],D=8,tail=2048,physical_projection=projected)
    return m

def initial_states():
    states={}
    for name,file in [('strong_warm','optimizer_R15_final.json'),('critical_warm','optimizer_critical_R15_resolved.json')]:
        path=ROOT/'vendor/results'/file
        d=json.loads(path.read_text())
        states[name]={'theta':d['theta'],'source':str(path.relative_to(ROOT)),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'old_physical_H':d['model']['physical'],'role':'warm_start_parameters_only; all new-H energies require new measurements'}
    return states
