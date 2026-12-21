"""Radius-dependent cPEPS initial states at the fixed reference Hamiltonian."""
from pathlib import Path
import os,sys,json,math,hashlib
from copy import deepcopy
from functools import lru_cache
here=Path(__file__).resolve().parent
root=Path(os.environ.get('SPHERE_ROOT',os.environ.get('CPEPS_ROOT',here.parents[1]/'assessment'))).resolve()
crit=root/'cpeps_criticality'
sys.path.insert(0,str(crit))
import engine_core as ec
index=json.loads((crit/'source_stability_v1/CHECKPOINT_INDEX.json').read_text())['files']
def record(file):
    raw=(root/file).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==index[file]['sha256']
    return json.loads(raw)
r2=record('cpeps_ground_state/joint/FROZEN_STATE.json')
r4=record('cpeps_criticality/descent_followup/contraction/MANIFEST.json')['states']
assert r2['theta'][1:]==r4['L16_base']['theta'][1:]==r4['L24_base']['theta'][1:]
@lru_cache(maxsize=64)
def _state(R,L):
    if R==5:raise ValueError('R=5 is held out')
    if R<=0 or not math.isfinite(R) or L<=0:raise ValueError('Expected positive finite R and L')
    if R==4 and L in (16,24):
        return r4[f'L{L}_base']
    # The R=4 archived tensors are exactly the R=2 absorbed-width transport.
    # Keep this common rule from R=2 to R=3 and R=6 with no fit to CFT data.
    opts=dict(R=R,L=L,g=68.,rbar=ec.DEFAULT_RBAR,xi=ec.DEFAULT_XI,source_transport='sqrt_radius')
    try:
        out=ec.build_state(r2,**opts,transport='physical' if R==2 else 'free_zero')
    except ValueError as ex:
        if 'Free-zero transport has no positive' not in str(ex):raise
        # Outside the feasible range, a log-linear bare-width continuation
        # matches both archived endpoints while keeping the bare width positive.
        out=ec.build_state(r2,**opts,transport='physical')
        theta=list(out['theta'])
        a2=r2['theta'][0];a4=r4['L16_base']['theta'][0]
        theta[0]=min(math.log(3.999),a2+(a4-a2)*math.log2(R/2.))
        out=ec.set_theta(out,theta)
        out['transport']['tensor']='bare_width_power_law_fallback'
    if R!=2:
        near='L16_base' if L/R<5 else 'L24_base'
        w=max(0.,min(1.,math.log2(R/2.)))
        out['coefficients']=[(1.-w)*a+w*b for a,b in zip(r2['coefficients'],r4[near]['coefficients'])]
        out['transport']['source_initialization']='clipped log-radius interpolation of R2 and R4 starting coefficients, refit before use'
    return out
def state(R,L):
    """Return an independent dict, with unmodified reference theta and a starting source."""
    if float(L)!=int(L):raise ValueError('L must be an integer')
    return deepcopy(_state(float(R),int(L)))
