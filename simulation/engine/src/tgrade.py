"""Grade 17, zero momentum, trivial square group, split by field parity.
The old 2+1 directions all obey this symmetry. Orbit sums combine conjugate
terms before solving the right eigenproblem in the invariant block.
"""
import numpy as np
import levels21 as lv,count21
def setup(m,N):
 global table
 lv.model=lambda n:(m.ix,m.w[:n],np.sqrt(.5/m.a[:n]))
 count21.sectors=[(0,0)]
 terms=count21.modes(17)[0,0]
 table={}
 for r,k in enumerate(['00','01']):
  ts=[lv.key(t) for t in terms if len(t)%2==r]
  assert len(set(ts))==len(ts)
  used=set();reps=[];weights=[];ptr=[]
  for t in ts:
   if t in used:continue
   orb=sorted(set(tuple(sorted(lv.op(g,q) for q in t)) for g in lv.group))
   assert not used.intersection(orb)
   used.update(orb)
   ptr.append(len(reps))
   for u in orb:
    v=tuple(sorted(lv.neg(q) for q in u))
    if u<=v:
     reps.append(u);weights.append((1+(v!=u))/np.sqrt(len(orb)))
  assert used==set(ts)
  table[k]=(tuple(reps),np.asarray(weights)[:,None],np.asarray(ptr))
  print('K17 scalar Fourier space',k,len(ts),'terms',len(ptr),'orbits')
def values(k,x,h,e):
 reps,weight,ix=table[k]
 P,D=lv.values(x,h,reps)
 F=np.add.reduceat(P.real*weight,ix,axis=0)
 T=np.add.reduceat(D.real*weight,ix,axis=0)+F*e
 return F,T
def train_one(k,train,solve):
 S=H=0.
 for x,h,e,w in train:
  F,T=values(k,x,h,e)
  S=S+(F*w)@F.T;H=H+(F*w)@T.T
 return solve(S,H,1+(k=='00'))
def apply(k,B,x,h,e,V,w):
 F,T=values(k,x,h,e)
 b=B.T@F;t=B.T@T
 return np.stack([(b*w)@b.T,(b*w)@t.T,(b*(w*V))@b.T])
