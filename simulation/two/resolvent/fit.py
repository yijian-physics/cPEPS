"""Hamiltonian residual fit from zero. Uses only physical samples and their proposal Jacobians."""
from space import *
import multiprocessing as mp
import hashlib
def source(j,m):
 # Regenerate the same proposal without referencing any trained 348-coefficient state
 from types import SimpleNamespace
 if not hasattr(m,'flow'):m.flow=Proposal(SimpleNamespace(m=m))
 rng=np.random.default_rng(632260300+300*1000+30000+j)
 x,ll=m.flow.draw(rng,128,22,5.)
 if j%4:
   g=np.array([1.23,1.12,1.12,1.12]+[1.045]*5)
   ll+=np.log(g).sum()-(x[:,:9]**2)@((g*g-1)*m.a[:9]);x[:,:9]*=g
 return x,ll
def energy(m,x):
 return m.b.energy(x)+29*delta(m)*.5*((x*x)@(m.b.F**2)-m.area*m.b.wick)
def delta(m):
 if not hasattr(m,'delta'):
  from vacuum import root
  z=np.load(root/'inputs/sphere300_cpeps.npz')
  ell=np.arange(73,4097);q=ell*(ell+1)/9;A=1+q/16
  alpha=np.sqrt((q+.25)/A);beta=4-np.sum(z['residues']/(q[:,None]+z['poles']),axis=1)
  m.delta=((2*ell+1)/A**2*(.5/beta-.5/alpha)).sum()/m.area
 return m.delta
def task(pipe,items,config):
 m,ss,Q,fixed=config
 batches=[]
 for j in items:
  x,ll=source(j,m)
  f=m.feats(x,ss,'f')
  batches.append((x,ll,f,energy(m,x)))
 pipe.send(len(batches))
 while True:
  b=pipe.recv()
  if b is None:return
  ans=[]
  for x,ll,f,V in batches:
   u,e,J=m.calc(x,f,fixed+Q@b,True)
   ans.append(np.column_stack([u,e+V,ll,J@Q]))
  pipe.send(np.concatenate(ans))
def zero(config,nblocks,fn,threads=6):
 m,ss,Q,fixed=config
 ctx=mp.get_context('fork');t=time.time();pipes=[];procs=[]
 print(fn,'threads',threads,'design',Q.shape,'storage',nblocks*128*sum((s['L']+1)**2 for s in ss)*4/1e9,flush=True)
 for j in range(threads):
  p,c=ctx.Pipe()
  proc=ctx.Process(target=task,args=(c,range(j,nblocks,threads),config));proc.start();procs.append(proc);pipes.append(p)
 try:
  print('ready',[p.recv() for p in pipes],round(time.time()-t,2),flush=True)
  n=Q.shape[1]
  b=np.zeros(n);records=[]
  for k,ridge in enumerate([1e-4,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-10,1e-10,1e-10]):
   for p in pipes:p.send(b)
   r=np.concatenate([p.recv() for p in pipes])
   u,e,ll=r[:,:3].T;J=r[:,3:]
   lw=ll-2*u
   w=np.exp(lw-lw.max());w/=w.sum()
   E=w@e;e-=E;J-=w@J
   C=(J.T*w)@J;g=J.T@(w*e)
   ess=1/(w@w);offset=w@u
   print(k,round(time.time()-t,2),E,w@e**2,ess,offset,max(abs(b)),flush=True)
   records.append(dict(iteration=k,energy=E,variance=w@e**2,ess=ess,meanU=offset,maxabs=max(abs(b))))
   if k==9:break
   R=(C+C.T)*.5;sc=np.maximum(np.sqrt(np.diag(R)),1e-16)
   delta_b=la.solve(R/sc/sc[:,None]+ridge*np.eye(n),-g/sc-ridge*sc*b,assume_a='pos')/sc
   b+=delta_b*([.6,.9][k] if k<2 else 1.)
  np.savez(out/(fn+".npz"),theta=b,offset=offset)
  table(out/(fn+'_train.csv'),records)
 finally:
  for p in pipes:p.send(None)
  for proc in procs:proc.join()
if __name__=='__main__':
 m=physical()
 s,Q,f,labels=form(m,R=14,full=12,cut=18)
 zero((m,s,Q,f),12,'origin',6)
