from optimize import *
def development(R,L):
 c=get(R,L)
 if R==6:
  b=get(R,L,'b')
  for k in c.arr:c.arr[k]=np.concatenate([c.arr[k],b.arr[k]])
  c.n+=b.n
 return c
def init8(R,L):
 s=load(here/f'results/eight{R}_{L}.json')
 return np.array(s['history'][-1]['t']),np.array(s['reg'])
def candidate6(L):
 c=development(6,L)
 t=initial(c)
 B=train(c,t)
 center=t.copy();reg=regular(c)*2
 reg[5:]*=2
 hist=[]
 for it in range(8):
  M,dm,y,v=prof(c,B,t)
  h=summary(c,t,B,dm);h['obs']=y;hist.append(h)
  print('R',6,L,it,'m',dm+c.m0,'UQ',y[2:4],'t',t.round(3),'g',h['grad'].round(3),'support',h['ess'],flush=True)
  if it==7:break
  tt,rr=minimize_at(c,B,t,dm,center,reg,ip=np.arange(5) if it==0 else None,o=144)
  d=tt-t
  for i in range(7):
   try:
    A,m,y,v=prof(c,B,t+d)
    if abs(m-dm)<.014 and support(c,t+d,v)[0]>.65:break
   except (ValueError,np.linalg.LinAlgError): pass
   d=d/2
  if np.max(abs(d))<3.e-4:break
  t=t+d
 write(here/f'results/eight6_{L}.json',dict(R=6,L=L,history=hist,reg=reg))
if __name__=='__main__':candidate6(int(sys.argv[1]))
